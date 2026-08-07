import os
import json
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_chroma import Chroma
from embedding import get_embedding_model

def load_chunks(filepath):
    """Loads JSON chunks from the given file path."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_documents(chunks):
    """Converts JSON dictionaries into LangChain Document objects."""
    documents = []
    for chunk in chunks:
        # LangChain & ChromaDB expect metadata values to be strings, ints, floats, or bools.
        # We MUST filter out None values (like missing chapters/sections) to prevent database errors.
        metadata = {k: v for k, v in chunk.get("metadata", {}).items() if v is not None}
        
        doc = Document(
            page_content=chunk.get("text", ""),
            metadata=metadata
        )
        documents.append(doc)
    return documents

def ingest_data():
    """Main function to ingest all JSON chunks into ChromaDB collections."""
    print("Initializing embedding model (this may take a moment if weights are still downloading)...")
    embedding_model = get_embedding_model()
    
    # Initialize Persistent ChromaDB Client directory
    persist_directory = os.path.join(os.getcwd(), "chroma_db_data")
    print(f"ChromaDB persistence directory set to: {persist_directory}")
    
    # Define mapping of domains to their respective JSON output files
    # The criminal domain finished successfully before the print crash, so we skip it to prevent duplicate ingestion.
    domain_files = {
        # "criminal": "output/criminal_chunks.json",
        "family": "output/family_chunks.json",
        "land": "output/land_chunks.json"
    }
    
    BATCH_SIZE = 32  # Adjust this depending on your CPU/RAM limits
    
    for domain, filepath in domain_files.items():
        collection_name = f"nyayasathi_{domain}"
        
        if not os.path.exists(filepath):
            print(f"Warning: File {filepath} not found. Skipping {domain} domain.")
            continue
            
        print(f"\n--- Processing {domain.upper()} Domain ---")
        raw_chunks = load_chunks(filepath)
        documents = create_documents(raw_chunks)
        
        print(f"Ingesting {len(documents)} documents into collection '{collection_name}'...")
        
        # Initialize an empty Chroma collection first
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=persist_directory
        )
        
        # Batch insert with progress bar
        for i in tqdm(range(0, len(documents), BATCH_SIZE), desc=f"Ingesting {domain} chunks"):
            batch = documents[i:i + BATCH_SIZE]
            vectorstore.add_documents(batch)
            
        print(f"Successfully ingested {domain} data!")
        
    print("\nAll data ingestion complete. ChromaDB is populated and ready for retrieval.")

if __name__ == "__main__":
    ingest_data()
