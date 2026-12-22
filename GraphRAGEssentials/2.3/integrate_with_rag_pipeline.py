# Cf. p. 34
import time
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_ollama import ChatOllama
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load and split the legal document
doc_path = Path(__file__).resolve().parent.parent / "examples" / "legal_doc.txt"
loader = TextLoader(doc_path, encoding="utf-8")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

# 2. Initialize Neo4j connection and LLM
graph = Neo4jGraph(
    url="bolt://localhost:7687",
    username="neo4j",
    password="password",
    enhanced_schema=True,
)

# Clear the database before ingesting the document
graph.query("MATCH (n) DETACH DELETE n")

llm = ChatOllama(
    model="gemma4:26b",
    temperature=0,
    reasoning=False,
    num_predict=2048,
)

# 3. Define a strict Pydantic schema (Literal[...] emits real JSON Schema enums for Ollama)
NodeType = Literal[
    "Law",
    "Section",
    "Role",
    "Right",
    "Obligation",
    "Penalty",
    "Authority",
    "DataCategory",
]
RelType = Literal[
    "CONTAINS",
    "DEFINES",
    "GRANTS",
    "IMPOSES",
    "ENFORCES",
    "APPLIES_TO",
    "REQUIRES",
]


class ExtractedNode(BaseModel):
    id: str = Field(description="Canonical human-readable entity name")
    type: NodeType = Field(description="Entity category")
    details: str = Field(
        description="Key factual details (amounts, deadlines, conditions, or definition)"
    )


class ExtractedRelationship(BaseModel):
    source_id: str = Field(description="Source entity id")
    source_type: NodeType = Field(description="Source entity type")
    type: RelType = Field(description="Relationship type")
    target_id: str = Field(description="Target entity id")
    target_type: NodeType = Field(description="Target entity type")


class ExtractedGraph(BaseModel):
    nodes: list[ExtractedNode] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)


extraction_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract a knowledge graph from legal text. "
            "Extract all key entities (the law, sections, roles like Consumer/Controller, "
            "rights, obligations, penalties, authorities, and data categories) and the "
            "relationships between them. "
            "Always use the EXACT id '{law_name}' for the Law node, and link obligations, "
            "rights, sections, and penalties extracted from the chunk to that Law node "
            "(e.g., Law -[:IMPOSES]-> Penalty, Law -[:IMPOSES]-> Obligation, Law -[:GRANTS]-> Right). "
            "Put specific numbers, dollar amounts, and deadlines in each node's `details` field.",
        ),
        (
            "human",
            "Extract the knowledge graph for '{law_name}' from this chunk:\n\n{text}",
        ),
    ]
)

extractor = extraction_prompt | llm.with_structured_output(ExtractedGraph)


def to_graph_document(
    extracted: ExtractedGraph, chunk, canonical_law: str
) -> GraphDocument:
    def normalize_id(entity_id: str, entity_type: str) -> str:
        # Entity resolution: ensure every chunk merges onto the same canonical Law node
        if entity_type == "Law":
            return canonical_law
        return entity_id.strip()

    node_map: dict[tuple[str, str], Node] = {}
    for n in extracted.nodes:
        nid = normalize_id(n.id, n.type)
        key = (nid, n.type)
        props = {"details": n.details.strip()} if n.details.strip() else {}
        if key not in node_map or (props and not node_map[key].properties):
            node_map[key] = Node(id=nid, type=n.type, properties=props)

    relationships: list[Relationship] = []
    for r in extracted.relationships:
        src_key = (normalize_id(r.source_id, r.source_type), r.source_type)
        tgt_key = (normalize_id(r.target_id, r.target_type), r.target_type)
        if src_key == tgt_key:
            continue
        if src_key not in node_map:
            node_map[src_key] = Node(id=src_key[0], type=src_key[1])
        if tgt_key not in node_map:
            node_map[tgt_key] = Node(id=tgt_key[0], type=tgt_key[1])
        relationships.append(
            Relationship(
                source=node_map[src_key],
                target=node_map[tgt_key],
                type=r.type,
            )
        )

    return GraphDocument(
        nodes=list(node_map.values()),
        relationships=relationships,
        source=chunk,
    )


# 4. Extract entities & relationships from the document chunks and store in Neo4j
canonical_law = "Veridia Digital Privacy and Data Protection Act of 2025"
print(f"Extracting graph from {len(chunks)} document chunk(s)...")
graph_documents: list[GraphDocument] = []
for i, chunk in enumerate(chunks, start=1):
    t0 = time.perf_counter()
    extracted = extractor.invoke({"law_name": canonical_law, "text": chunk.page_content})
    gd = to_graph_document(extracted, chunk, canonical_law)
    elapsed = time.perf_counter() - t0
    print(
        f"  Chunk {i}/{len(chunks)}: {len(gd.nodes)} nodes, "
        f"{len(gd.relationships)} relationships ({elapsed:.1f}s)"
    )
    graph_documents.append(gd)

graph.add_graph_documents(
    graph_documents,
    include_source=True,  # Set to False to omit (:Document)-[:MENTIONS]->() links
    baseEntityLabel=True,
)
graph.refresh_schema()

total_nodes = sum(len(gd.nodes) for gd in graph_documents)
total_rels = sum(len(gd.relationships) for gd in graph_documents)
print(f"Ingested {total_nodes} nodes and {total_rels} relationships into Neo4j.")

# 5. Query the knowledge graph with GraphCypherQAChain
cypher_prompt = PromptTemplate(
    input_variables=["schema", "question"],
    template="""Task: Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema.
Do not use any other relationship types or properties that are not provided.
Prefer querying the domain entity nodes (e.g., Law, Section, Penalty, Obligation, Right, Authority, Role, DataCategory) and their `id` and `details` properties, as well as the relationships between them.
Always use case-insensitive substring matching with `toLower(...) CONTAINS '...'` (NEVER `=`) using SHORT single-word keywords (e.g., `'veridia'`, `'breach'`), because schema examples may be truncated and node IDs use short names.
Filter a node ONLY by keywords describing that node itself — NEVER filter `Penalty` or `Obligation` nodes by the full title of the `Law`; instead filter the `Law` node (e.g., `WHERE toLower(l.id) CONTAINS 'veridia'`) and traverse 1 to 2 hops (`MATCH (l)-[*1..2]->(p:Penalty)`), because entities may be connected directly to `Law` or via an intermediate `Section` or `Authority` node.
When filtering on text, check BOTH `id` and `details` (e.g., `toLower(o.id) CONTAINS 'breach' OR toLower(o.details) CONTAINS 'breach'`).
When a question asks for multiple independent facts (e.g., penalties AND breach notification deadline), return them via `UNION` (with identical column aliases) so an empty branch never suppresses results from the other branch.
Return descriptive property aliases rather than raw nodes.
Do not include any explanations or apologies in your responses.
Do not include any text except the generated Cypher statement.

Schema:
{schema}

The question is:
{question}""",
)

chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    cypher_prompt=cypher_prompt,
    verbose=True,
    allow_dangerous_requests=True,
)

# 6. Ask a question about the ingested statute
question = (
    "What are the penalties for violating the Veridia Digital Privacy and "
    "Data Protection Act, and what is the data breach notification deadline?"
)
response = chain.invoke({"query": question})
print("\nAnswer:")
print(response["result"])
