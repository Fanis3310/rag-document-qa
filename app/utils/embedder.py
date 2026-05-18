"""Embedding generation utilities."""
from typing import List
from sentence_transformers import SentenceTransformer


def get_embedder():
    """Load and return the embedding model."""
    return SentenceTransformer('all-MiniLM-L6-v2')


def generate_embeddings(chunks: List[str], model) -> List[List[float]]:
    """Generate embeddings for text chunks.

    Args:
        chunks: List of text chunks
        model: Sentence Transformer model

    Returns:
        List of embedding vectors
    """
    return model.encode(chunks).tolist()


def embed_query(query: str, model) -> List[float]:
    """Generate embedding for a query string.

    Args:
        query: Query text
        model: Sentence Transformer model

    Returns:
        Query embedding vector
    """
    return model.encode(query).tolist()