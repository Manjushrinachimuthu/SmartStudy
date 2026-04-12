"""
Backend package for Smart Study Assistant.
"""

from .embedding import EmbeddingGenerator
from .vectordb import VectorDatabase
from .document import DocumentProcessor
from .agent import StudyAgent

__all__ = ["EmbeddingGenerator", "VectorDatabase", "DocumentProcessor", "StudyAgent"]
