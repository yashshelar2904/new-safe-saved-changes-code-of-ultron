import time
from pathlib import Path
import chromadb

# Set up local persistent storage folder
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "memory" / "chroma_db"

# Initialize ChromaDB persistent client
client = chromadb.PersistentClient(path=str(CHROMA_PATH))

# Create or retrieve the ALTRON memory collection
memory_collection = client.get_or_create_collection(
    name="altron_memory",
    metadata={"hnsw:space": "cosine"}
)


def save_memory(content: str, category: str = "general") -> str:
    """
    Saves a text memory into the ChromaDB vector database.
    """
    if not content or not content.strip():
        return "No memory content provided."

    doc_id = f"mem_{int(time.time() * 1000)}"
    memory_collection.add(
        documents=[content.strip()],
        metadatas=[{"category": category, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}],
        ids=[doc_id]
    )
    return f"Memory saved successfully (ID: {doc_id})."


def recall_memory(query: str, top_k: int = 3) -> str:
    """
    Searches the vector database for memories relevant to the query string.
    """
    if not query or not query.strip():
        return ""

    results = memory_collection.query(
        query_texts=[query.strip()],
        n_results=top_k
    )

    documents = results.get("documents", [[]])[0]
    if not documents:
        return ""

    formatted_memories = "\n".join([f"- {doc}" for doc in documents])
    return formatted_memories