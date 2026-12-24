import os
from langchain_huggingface import HuggingFaceEmbeddings
import torch

class E5HuggingFaceEmbeddings(HuggingFaceEmbeddings):
    """
    Wrapper for E5 models to automatically prepend required prefixes.
    """
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed_texts = [f"passage: {text}" for text in texts]
        return super().embed_documents(prefixed_texts)

    def embed_query(self, text: str) -> list[float]:
        prefixed_text = f"query: {text}"
        return super().embed_query(prefixed_text)

def get_embedding_model():
    """
    Initializes and returns the multilingual-e5-large embedding model.
    """
    model_name = "intfloat/multilingual-e5-large"
    env_device = os.getenv("EMBEDDING_DEVICE", "").strip().lower()
    device = env_device if env_device in ("cpu", "cuda") else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading embedding model: {model_name} on {device.upper()}...")
    
    model_kwargs = {'device': device, 'local_files_only': True}
    encode_kwargs = {'normalize_embeddings': True} 

    embeddings = E5HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

    return embeddings

if __name__ == "__main__":
    # Test block to verify it works when the script is run directly
    print("Initializing test sequence...")
    model = get_embedding_model()
    print("✅ Model loaded successfully.")
    
    sample_text = "जग्गा दर्ता कसरी गर्ने?"
    vector = model.embed_query(sample_text)
    print(f"✅ Generated vector for Nepali text. Length: {len(vector)}")
