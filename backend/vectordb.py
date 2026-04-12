"""
Vector database module using FAISS for efficient similarity search.
"""

import faiss
import numpy as np
from typing import List, Tuple, Optional
import requests
import json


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
        if self.index is None or self.index.ntotal == 0:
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


class EndeeVectorDatabase:
    """Endee server-based vector database for storing and retrieving text embeddings."""

    def __init__(
        self,
        embedding_dim: int,
        server_url: str = "http://localhost:8080",
        index_name: str = "smartstudy_index",
        auth_token: str = None,
    ):
        """
        Initialize the Endee vector database client.

        Args:
            embedding_dim: Dimension of the embedding vectors.
            server_url: URL of the Endee server.
            index_name: Name of the index to use.
            auth_token: Optional authentication token.
        """
        self.embedding_dim = embedding_dim
        self.server_url = server_url.rstrip("/")
        self.index_name = index_name
        self.auth_token = auth_token
        self.text_chunks: List[str] = []
        self._local_chunks_map = {}
        self._chunk_counter = 0
        self._initialize_index()

    def _get_headers(self) -> dict:
        """Get headers for API requests."""
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = self.auth_token
        return headers

    def _initialize_index(self) -> None:
        """Create index on Endee server if it doesn't exist."""
        try:
            response = requests.get(
                f"{self.server_url}/api/v1/index/list",
                headers=self._get_headers(),
                timeout=10,
            )
            if response.status_code == 200:
                indexes = response.json().get("indexes", [])
                index_exists = any(
                    idx.get("name") == self.index_name for idx in indexes
                )

                if not index_exists:
                    self._create_index()
                else:
                    print(f"Using existing index: {self.index_name}")
            else:
                self._create_index()
        except Exception as e:
            print(f"Error checking index list: {e}")
            self._create_index()

    def _create_index(self) -> None:
        """Create a new index on the Endee server."""
        config = {
            "index_name": self.index_name,
            "dim": self.embedding_dim,
            "space_type": "cosine",
            "sparse_model": "None",
        }
        try:
            response = requests.post(
                f"{self.server_url}/api/v1/index/create",
                headers=self._get_headers(),
                json=config,
                timeout=30,
            )
            if response.status_code == 200:
                print(f"Created Endee index: {self.index_name}")
            else:
                print(f"Failed to create index: {response.text}")
        except Exception as e:
            print(f"Error creating index: {e}")

    def add_embeddings(self, embeddings: np.ndarray, texts: List[str]) -> None:
        """
        Add embeddings and their corresponding text chunks to the database.

        Args:
            embeddings: NumPy array of embeddings with shape (n, embedding_dim).
            texts: List of text strings corresponding to the embeddings.
        """
        if embeddings.shape[0] != len(texts):
            raise ValueError("Number of embeddings must match number of texts")

        vectors = []
        for i, text in enumerate(texts):
            vector_id = f"chunk_{self._chunk_counter}"
            self._local_chunks_map[vector_id] = text
            self._chunk_counter += 1

            vector = {
                "id": vector_id,
                "vector": embeddings[i].tolist(),
                "meta": json.dumps({"text": text}),
            }
            vectors.append(vector)

        try:
            response = requests.post(
                f"{self.server_url}/api/v1/index/{self.index_name}/vector/insert",
                headers=self._get_headers(),
                json=vectors,
                timeout=60,
            )
            if response.status_code == 200:
                self.text_chunks.extend(texts)
                print(f"Added {len(texts)} text chunks to Endee database")
            else:
                print(f"Failed to add vectors: {response.text}")
        except Exception as e:
            print(f"Error adding vectors: {e}")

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
        query_vector = query_embedding.tolist()

        search_payload = {
            "vector": query_vector,
            "k": top_k,
        }

        try:
            response = requests.post(
                f"{self.server_url}/api/v1/index/{self.index_name}/search",
                headers=self._get_headers(),
                json=search_payload,
                timeout=30,
            )

            if response.status_code == 200:
                results = response.json()
                result_texts = []
                scores = []

                if "results" in results:
                    for item in results["results"]:
                        vector_id = item.get("id", "")
                        text = self._local_chunks_map.get(vector_id, "")
                        if text:
                            result_texts.append(text)
                            scores.append(item.get("score", 0.0))

                return result_texts, scores
            else:
                print(f"Search failed: {response.text}")
                return [], []
        except Exception as e:
            print(f"Error during search: {e}")
            return [], []

    def get_chunk_count(self) -> int:
        """Get the number of text chunks in the database."""
        return len(self.text_chunks)

    def clear(self) -> None:
        """Clear all data from the vector database."""
        try:
            requests.delete(
                f"{self.server_url}/api/v1/index/{self.index_name}/delete",
                headers=self._get_headers(),
                timeout=10,
            )
            self._initialize_index()
            self.text_chunks = []
            self._local_chunks_map = {}
            self._chunk_counter = 0
            print("Endee vector database cleared")
        except Exception as e:
            print(f"Error clearing database: {e}")

    def save(self, index_path: str, texts_path: str) -> None:
        """Save is not applicable for Endee (server-side)."""
        print("Save not applicable for Endee - data is stored on server")

    def load(self, index_path: str, texts_path: str) -> None:
        """Load is not applicable for Endee (server-side)."""
        print("Load not applicable for Endee - data is stored on server")
