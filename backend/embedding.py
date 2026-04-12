"""
Embedding module for generating sentence embeddings using sentence-transformers.
"""

from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingGenerator:
    """Generates embeddings for text using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding generator.

        Args:
            model_name: Name of the sentence-transformer model to use.
        """
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the sentence-transformer model."""
        print(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        print("Embedding model loaded successfully")

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of texts into embeddings.

        Args:
            texts: List of text strings to encode.

        Returns:
            NumPy array of embeddings with shape (n_texts, embedding_dim).
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string.

        Args:
            query: The query string to encode.

        Returns:
            NumPy array of the query embedding.
        """
        return self.encode([query])[0]

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.

        Returns:
            The embedding dimension.
        """
        return self.model.get_sentence_embedding_dimension()
