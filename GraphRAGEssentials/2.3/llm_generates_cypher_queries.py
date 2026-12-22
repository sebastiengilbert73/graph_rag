# Cf. p. 34
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain

# Initialize Neo4j connection (with enhanced schema to include sample property values)
graph = Neo4jGraph(
    url="bolt://localhost:7687",
    username="neo4j",
    password="password",
    enhanced_schema=True,
)

# Initialize the language model
llm = ChatOllama(model="gemma4:26b", temperature=0)

# Custom prompt encouraging case-insensitive string filtering in Cypher
cypher_prompt = PromptTemplate(
    input_variables=["schema", "question"],
    template="""Task: Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema.
Do not use any other relationship types or properties that are not provided.
Always use case-insensitive matching with toLower() when filtering string properties (e.g., WHERE toLower(l.title) CONTAINS 'data privacy').
Return descriptive property aliases (e.g., RETURN c.name AS case_name, l.title AS law_title) rather than raw nodes.
Do not include any explanations or apologies in your responses.
Do not include any text except the generated Cypher statement.

Schema:
{schema}

The question is:
{question}""",
)

# Create a GraphCypherQAChain for querying the graph
chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    cypher_prompt=cypher_prompt,
    verbose=True,
    allow_dangerous_requests=True,
)

# Let the LLM generate the Cypher query
response = chain.invoke({"query": "Find all cases citing data privacy laws."})
print(response["result"])
