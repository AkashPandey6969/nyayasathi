import os
import sys
import json
import argparse
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_chroma import Chroma

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from embedding import get_embedding_model

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

FILES = {
    "criminal": "criminal_chunks.json",
    "family": "family_chunks.json",
    "land": "land_chunks.json"
}

def reingest(domain: str, batch_size: int = 32):
    if domain not in FILES:
        print(f"Unknown domain: {domain}. Choices: {list(FILES.keys())}")
        return

    persist_directory = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db_data")
    json_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", FILES[domain])
    collection_name = f"nyayasathi_{domain}"

    print(f"\n==========================================")
    print(f"RE-INGESTING: {collection_name}")
    print(f"Source JSON: {json_file}")
    print(f"==========================================")

    print("Loading embedding model...")
    embedding_model = get_embedding_model()

    print(f"Connecting to Chroma collection '{collection_name}'...")
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=persist_directory
    )

    try:
        current_count = vectorstore._collection.count()
        print(f"Current count in {collection_name}: {current_count}")
    except Exception as e:
        print(f"Collection count warning: {e}")

    print(f"Resetting old collection '{collection_name}'...")
    try:
        vectorstore.delete_collection()
    except Exception as e:
        print(f"delete_collection note: {e}")

    # Re-initialize fresh collection
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=persist_directory
    )

    print(f"Reading cleaned chunks from: {json_file}")
    with open(json_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    documents = []
    for chunk in chunks:
        metadata = {k: v for k, v in chunk.get("metadata", {}).items() if v is not None}
        doc = Document(
            page_content=chunk.get("text", ""),
            metadata=metadata
        )
        documents.append(doc)

    print(f"Ingesting {len(documents)} clean documents into '{collection_name}'...")
    for i in tqdm(range(0, len(documents), batch_size), desc=f"Re-ingesting {domain}"):
        batch = documents[i:i + batch_size]
        vectorstore.add_documents(batch)

    new_count = vectorstore._collection.count()
    print(f"\n✅ Successfully re-ingested {collection_name}! Verified new document count: {new_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, default="criminal", choices=["criminal", "family", "land", "all"])
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    if args.domain == "all":
        for d in ["criminal", "family", "land"]:
            reingest(d, args.batch_size)
    else:
        reingest(args.domain, args.batch_size)
