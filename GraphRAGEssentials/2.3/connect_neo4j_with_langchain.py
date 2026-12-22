# Cf. p. 33
from langchain_ollama import ChatOllama
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain

# Initialize Neo4j connection
graph = Neo4jGraph(url="bolt://localhost:7687", username="neo4j", password="password")

# Initialize the language model
llm = ChatOllama(model="gemma4:26b", temperature=0)

# Create a GraphCypherQAChain for querying the graph
chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True,
)

# Example query: Who does Case A cite?
response = chain.invoke({"query": "Which laws does Case A cite?"})
print (response["result"])