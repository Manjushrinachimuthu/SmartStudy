"""
Vector database module using FAISS for efficient similarity search.
"""

import faiss
import numpy as np
from typing import List, Tuple, Optional


class VectorDatabase:
    """FAISS-based vector database for storing and retrieving text embeddings."""

    def __init__(self, embedding_dim: int):
        """
        Initialize the vector database.

        Args:
            embedding_dim: Dimension of the embedding vectors.
        """
        self.embedding_dim = embedding_dim
        self.index: Optional[faiss.Index] = None
        self.text_chunks: List[str] = []
        self._initialize_index()

    def _initialize_index(self):
        """Initialize the FAISS index with Inner Product (cosine similarity)."""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        print(f"FAISS index initialized with dimension {self.embedding_dim}")

    def add_embeddings(self, embeddings: np.ndarray, texts: List[str]) -> None:
        """
        Add embeddings and their corresponding text chunks to the database.

        Args:
            embeddings: NumPy array of embeddings with shape (n, embedding_dim).
            texts: List of text strings corresponding to the embeddings.
        """
        if embeddings.shape[0] != len(texts):
            raise ValueError("Number of embeddings must match number of texts")

        # Normalize embeddings for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embeddings = embeddings / (norms + 1e-8)

        self.index.add(normalized_embeddings)
        self.text_chunks.extend(texts)
        print(f"Added {len(texts)} text chunks to the vector database")

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> Tuple[List[str], List[float]]:
        """
        Search for the most similar text chunks to the query embedding.

        Args:
            query_embedding: The query embedding as a NumPy array.
            top_k: Number of top results to return.

        Returns:
            Tuple of (list of text chunks, list of similarity scores).
        """
        if self.index.ntotal == 0:
            return [], []

        # Normalize query embedding
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        query_norm = query_norm.reshape(1, -1).astype(np.float32)

        # Search the index
        distances, indices = self.index.search(
            query_norm, min(top_k, self.index.ntotal)
        )

        # Retrieve corresponding texts and scores
        results = []
        scores = []

        for idx, distance in zip(indices[0], distances[0]):
            if idx >= 0 and idx < len(self.text_chunks):
                results.append(self.text_chunks[idx])
                scores.append(float(distance))

        return results, scores

    def get_chunk_count(self) -> int:
        """Get the number of text chunks in the database."""
        return len(self.text_chunks)

    def clear(self) -> None:
        """Clear all data from the vector database."""
        self._initialize_index()
        self.text_chunks = []
        print("Vector database cleared")

    def save(self, index_path: str, texts_path: str) -> None:
        """
        Save the index and text chunks to files.

        Args:
            index_path: Path to save the FAISS index.
            texts_path: Path to save the text chunks.
        """
        faiss.write_index(self.index, index_path)
        np.save(texts_path, np.array(self.text_chunks, dtype=object))
        print(f"Saved index to {index_path} and texts to {texts_path}")

    def load(self, index_path: str, texts_path: str) -> None:
        """
        Load the index and text chunks from files.

        Args:
            index_path: Path to load the FAISS index from.
            texts_path: Path to load the text chunks from.
        """
        self.index = faiss.read_index(index_path)
        self.text_chunks = np.load(texts_path, allow_pickle=True).tolist()
        print(
            f"Loaded index from {index_path} and {len(self.text_chunks)} texts from {texts_path}"
        )
