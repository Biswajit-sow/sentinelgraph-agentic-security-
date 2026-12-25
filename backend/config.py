import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from neo4j import GraphDatabase

# ==========================================
# 1. Load environment variables
# ==========================================

load_dotenv(override=True)

required_keys = [
    "LANGSMITH_API_KEY",
    "GROQ_API_KEY",
    "PINECONE_API_KEY",
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD"
]

missing_keys = [
    key for key in required_keys
    if not os.getenv(key)
]

if missing_keys:
    raise ValueError(
        f"Missing environment variables: {', '.join(missing_keys)}"
    )

os.environ["LANGCHAIN_TRACING_V2"] = "true"


# ==========================================
# 2. LLM
# ==========================================

def get_llm():
    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model="openai/gpt-oss-120b",
        temperature=0
    )

    return llm


# ==========================================
# 3. Embedding model
# ==========================================

def get_embedder():
    embedder = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return embedder


# ==========================================
# 4. Pinecone
# ==========================================

def get_pinecone_index():
    pc = Pinecone(
        api_key=os.getenv("PINECONE_API_KEY")
    )

    index = pc.Index(
        os.getenv("PINECONE_INDEX_NAME")
    )

    return index


# ==========================================
# 5. Neo4j
# ==========================================

def get_neo4j_driver():
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(
            os.getenv("NEO4J_USERNAME"),
            os.getenv("NEO4J_PASSWORD")
        )
    )

    return driver


# ==========================================
# 6. Configuration check
# ==========================================

if __name__ == "__main__":
    llm= get_llm()
    response=llm.invoke("Say hello in 3 words")
    print(response.content)

    embedder = get_embedder()

    sentence = "AI security protects applications from malicious attacks."

    embedding = embedder.encode(sentence)

    print("Embedding dimensions:", len(embedding))

    index=get_pinecone_index()
    stats=index.describe_index_stats()
    print(stats)

    driver = get_neo4j_driver()

    try:
        driver.verify_connectivity()
        print("Neo4j Connected Successfully!")

    finally:
        driver.close()