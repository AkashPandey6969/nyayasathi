import os
import sys
import json
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_chroma import Chroma

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from embedding import get_embedding_model

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def reingest_land():
    persist_directory = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db_data")
    land_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "land_chunks.json")
    collection_name = "nyayasathi_land"

    print("Loading embedding model...")
    embedding_model = get_embedding_model()

    print(f"Connecting to Chroma collection '{collection_name}'...")
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=persist_directory
    )

    current_count = vectorstore._collection.count()
    print(f"Current count in {collection_name}: {current_count}")

    print("Resetting old land collection...")
    # Delete the old collection to prevent duplicate records
    vectorstore.delete_collection()

    # Re-initialize fresh collection
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=persist_directory
    )

    print(f"Reading cleaned chunks from: {land_file}")
    with open(land_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    documents = []
    for chunk in chunks:
        metadata = {k: v for k, v in chunk.get("metadata", {}).items() if v is not None}
        doc = Document(
            page_content=chunk.get("text", ""),
            metadata=metadata
        )
        documents.append(doc)

    print(f"Ingesting {len(documents)} clean documents...")
    BATCH_SIZE = 32
    for i in tqdm(range(0, len(documents), BATCH_SIZE), desc="Re-ingesting clean land chunks"):
        batch = documents[i:i + BATCH_SIZE]
        vectorstore.add_documents(batch)

    new_count = vectorstore._collection.count()
    print(f"\n✅ Successfully re-ingested {collection_name}! Verified new document count: {new_count}")

if __name__ == "__main__":
    reingest_land()
