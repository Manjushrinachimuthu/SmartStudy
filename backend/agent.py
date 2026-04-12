"""
Agent module for intelligent decision-making between vector search and LLM generation.
"""

from typing import Tuple, Optional
import numpy as np


class StudyAgent:
    """Agentic AI that decides between vector search and LLM generation."""

    def __init__(
        self,
        embedding_generator,
        vector_db,
        threshold: float = 0.5,
        use_llm: bool = True,
    ):
        """
        Initialize the study agent.

        Args:
            embedding_generator: Instance of EmbeddingGenerator.
            vector_db: Instance of VectorDatabase.
            threshold: Similarity threshold for vector search (0-1).
            use_llm: Whether to use LLM fallback (if False, uses rule-based).
        """
        self.embedding_generator = embedding_generator
        self.vector_db = vector_db
        self.threshold = threshold
        self.use_llm = use_llm

    def query(self, user_query: str) -> Tuple[str, str, float]:
        """
        Process a user query using the agentic approach.

        Args:
            user_query: The user's question.

        Returns:
            Tuple of (response, source, similarity_score).
        """
        # Step 1: Check if vector database has any documents
        if self.vector_db.get_chunk_count() == 0:
            return self._generate_fallback_response(user_query, "empty_db")

        # Step 2: Convert query to embedding
        query_embedding = self.embedding_generator.encode_query(user_query)

        # Step 3: Search vector database
        results, scores = self.vector_db.search(query_embedding, top_k=3)

        # Step 4: Check similarity threshold
        if not scores:
            return self._generate_fallback_response(user_query, "no_match")

        best_score = scores[0]
        best_result = results[0] if results else ""

        # Step 5: Decide based on threshold
        if best_score >= self.threshold:
            # Use vector database result
            return (
                self._format_vector_response(best_result, best_score),
                "Vector DB",
                best_score,
            )
        else:
            # Fall back to LLM/generative response
            return self._generate_fallback_response(user_query, "low_similarity")

    def _format_vector_response(self, context: str, score: float) -> str:
        """
        Format the response from vector database.

        Args:
            context: Retrieved context from vector DB.
            score: Similarity score.

        Returns:
            Formatted response string.
        """
        return f"Based on your documents:\n\n{context}\n\n(Similarity: {score:.2f})"

    def _generate_fallback_response(
        self, query: str, reason: str
    ) -> Tuple[str, str, float]:
        """
        Generate a fallback response using LLM or rule-based approach.

        Args:
            query: The user's question.
            reason: Reason for falling back (empty_db, no_match, low_similarity).

        Returns:
            Tuple of (response, source, similarity_score).
        """
        if self.use_llm:
            # Use LLM for response (placeholder - replace with actual API call)
            response = self._call_llm(query)
        else:
            # Rule-based fallback
            response = self._rule_based_response(query)

        return response, "LLM", 0.0

    def _call_llm(self, query: str) -> str:
        """
        Call an LLM API to generate a response.

        This is a placeholder function. Replace with actual LLM API call
        (e.g., OpenAI, Anthropic, Google Gemini, etc.).

        Args:
            query: The user's question.

        Returns:
            Generated response string.
        """
        # Placeholder response - replace with actual LLM API integration
        # Example with OpenAI:
        # import openai
        # response = openai.ChatCompletion.create(
        #     model="gpt-3.5-turbo",
        #     messages=[{"role": "user", "content": query}]
        # )
        # return response.choices[0].message.content

        return (
            f"I don't have specific information about '{query}' in your uploaded documents. "
            f"However, I can help you with general knowledge on this topic.\n\n"
            f"To get a specific answer, please:\n"
            f"1. Upload relevant PDF or TXT files containing information about this topic\n"
            f"2. Or configure an LLM API key in the agent.py file for more comprehensive responses.\n\n"
            f"How can I help you further?"
        )

    def _rule_based_response(self, query: str) -> str:
        """
        Generate a rule-based response when LLM is not available.

        Args:
            query: The user's question.

        Returns:
            Rule-based response string.
        """
        query_lower = query.lower()

        greetings = ["hello", "hi", "hey", "greetings"]
        if any(greet in query_lower for greet in greetings):
            return "Hello! I'm your Smart Study Assistant. Upload some documents and ask me questions about them!"

        help_keywords = ["help", "what can you do", "capabilities"]
        if any(kw in query_lower for kw in help_keywords):
            return (
                "I can help you:\n"
                "1. Answer questions about your uploaded PDF/TXT files\n"
                "2. Search through your documents for specific information\n"
                "3. Provide general answers when no documents are available\n\n"
                "Just upload a file and ask me anything!"
            )

        return (
            f"I couldn't find a relevant answer in your documents for: '{query}'\n\n"
            f"Please upload documents containing this information, or try rephrasing your question."
        )

    def set_threshold(self, threshold: float) -> None:
        """
        Update the similarity threshold.

        Args:
            threshold: New threshold value (0-1).
        """
        if 0 <= threshold <= 1:
            self.threshold = threshold
            print(f"Threshold updated to {threshold}")
        else:
            print(f"Invalid threshold value: {threshold}. Must be between 0 and 1.")

    def get_status(self) -> dict:
        """
        Get the current status of the agent.

        Returns:
            Dictionary with agent status information.
        """
        return {
            "threshold": self.threshold,
            "use_llm": self.use_llm,
            "document_count": self.vector_db.get_chunk_count(),
            "embedding_dim": self.embedding_generator.get_embedding_dimension(),
        }
