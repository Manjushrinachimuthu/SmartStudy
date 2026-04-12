"""
Study features module for Smart Study Assistant.
Includes summarization, flashcards, quiz generation, and concept extraction.
"""

import re
from typing import List, Tuple, Dict


class StudyFeatures:
    """Enhanced study tools for document learning."""

    def __init__(self):
        """Initialize study features."""
        self.notes = []
        self.flashcards = []
        self.quizzes = []

    def summarize_text(self, text: str, num_sentences: int = 5) -> str:
        """
        Generate a summary of the text by extracting key sentences.

        Args:
            text: Input text to summarize.
            num_sentences: Number of sentences in summary.

        Returns:
            Generated summary.
        """
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        if not sentences:
            return text[:500] + "..." if len(text) > 500 else text

        # Score sentences by length and keyword presence
        keywords = self._extract_keywords(text)

        scored_sentences = []
        for sent in sentences:
            score = len(sent) / 100  # Prefer medium length
            for kw in keywords[:10]:
                if kw.lower() in sent.lower():
                    score += 1
            scored_sentences.append((sent, score))

        # Sort by score and take top sentences
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        top_sentences = [s[0] for s in scored_sentences[:num_sentences]]

        # Restore original order
        summary_sentences = []
        for sent in sentences:
            if sent in top_sentences and sent not in summary_sentences:
                summary_sentences.append(sent)

        return " ".join(summary_sentences[:num_sentences])

    def _extract_keywords(self, text: str, top_n: int = 15) -> List[str]:
        """Extract important keywords from text."""
        # Common stop words
        stop_words = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "as",
            "is",
            "was",
            "are",
            "were",
            "been",
            "be",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "must",
            "shall",
            "can",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "they",
            "them",
            "their",
        }

        words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
        word_freq = {}

        for word in words:
            if word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1

        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [w[0] for w in sorted_words[:top_n]]

    def generate_flashcards(
        self, text: str, num_cards: int = 5
    ) -> List[Tuple[str, str]]:
        """
        Generate flashcards from text content.

        Args:
            text: Source text.
            num_cards: Number of flashcards to generate.

        Returns:
            List of (question, answer) tuples.
        """
        keywords = self._extract_keywords(text, top_n=num_cards * 2)

        flashcards = []
        for kw in keywords[:num_cards]:
            # Find sentences containing the keyword
            sentences = re.split(r"(?<=[.!?])\s+", text)
            relevant = [s for s in sentences if kw.lower() in s.lower()]

            if relevant:
                question = f"What do you know about '{kw}'?"
                answer = relevant[0].strip()
                flashcards.append((question, answer))

        return flashcards[:num_cards]

    def generate_quiz(self, text: str, num_questions: int = 3) -> List[Dict]:
        """
        Generate quiz questions from text.

        Args:
            text: Source text.
            num_questions: Number of questions to generate.

        Returns:
            List of question dictionaries with options.
        """
        keywords = self._extract_keywords(text, top_n=num_questions * 3)

        quizzes = []
        for kw in keywords[:num_questions]:
            question = f"Which of the following is discussed in the text?"
            correct = kw.capitalize()

            # Generate wrong options
            other_keywords = [k.capitalize() for k in keywords if k != kw][:3]
            while len(other_keywords) < 3:
                other_keywords.append(f"Option{len(other_keywords) + 1}")

            options = [correct] + other_keywords[:3]
            import random

            random.shuffle(options)

            quizzes.append(
                {
                    "question": question,
                    "options": options,
                    "correct": correct,
                    "keyword": kw,
                }
            )

        return quizzes[:num_questions]

    def extract_concepts(self, text: str) -> List[Dict]:
        """
        Extract key concepts from text.

        Args:
            text: Source text.

        Returns:
            List of concept dictionaries.
        """
        keywords = self._extract_keywords(text, top_n=20)

        concepts = []
        for kw in keywords:
            # Find related context
            sentences = re.split(r"(?<=[.!?])\s+", text)
            relevant = [s for s in sentences if kw.lower() in s.lower()]

            concepts.append(
                {
                    "term": kw,
                    "definition": relevant[0].strip()
                    if relevant
                    else "Related to " + kw,
                    "occurrences": sum(1 for s in sentences if kw.lower() in s.lower()),
                }
            )

        return concepts[:10]

    def save_note(self, title: str, content: str) -> None:
        """Save a study note."""
        self.notes.append(
            {"title": title, "content": content, "id": len(self.notes) + 1}
        )

    def get_notes(self) -> List[Dict]:
        """Get all saved notes."""
        return self.notes

    def delete_note(self, note_id: int) -> bool:
        """Delete a note by ID."""
        self.notes = [n for n in self.notes if n["id"] != note_id]
        return True
