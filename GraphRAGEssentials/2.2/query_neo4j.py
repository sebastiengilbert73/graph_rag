from neo4j import GraphDatabase

# Connect to Neo4j
uri = "bolt://localhost:7687"
driver = GraphDatabase.driver(uri, auth=("neo4j", "password"))

# Query function
def query_legal_cases():
    with driver.session() as session:
        result = session.run("MATCH (c:Case)-[:CITES]->(l:Law) RETURN c.name, l.title")
        for record in result:
            print(f"{record['c.name']} cites {record['l.title']}")

# Run the query
query_legal_cases()
driver.close()
