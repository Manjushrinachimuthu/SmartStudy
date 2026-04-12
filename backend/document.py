"""
Document processing module for handling PDF and TXT files.
"""

from typing import List
import os


class DocumentProcessor:
    """Processes PDF and TXT files, extracting text and splitting into chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize the document processor.

        Args:
            chunk_size: Maximum number of characters per chunk.
            chunk_overlap: Number of overlapping characters between chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text_from_file(self, file_path: str) -> str:
        """
        Extract text from a PDF or TXT file.

        Args:
            file_path: Path to the file.

        Returns:
            Extracted text as a string.
        """
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            return self._extract_from_pdf(file_path)
        elif ext == ".txt":
            return self._extract_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def _extract_from_pdf(self, file_path: str) -> str:
        """Extract text from a PDF file."""
        try:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            raise RuntimeError(f"Error extracting PDF: {str(e)}")

    def _extract_from_txt(self, file_path: str) -> str:
        """Extract text from a TXT file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            raise RuntimeError(f"Error reading TXT file: {str(e)}")

    def extract_text_from_uploaded_file(self, uploaded_file) -> str:
        """
        Extract text from an uploaded Streamlit file.

        Args:
            uploaded_file: Streamlit uploaded file object.

        Returns:
            Extracted text as a string.
        """
        ext = os.path.splitext(uploaded_file.name)[1].lower()

        if ext == ".pdf":
            return self._extract_from_uploaded_pdf(uploaded_file)
        elif ext == ".txt":
            return uploaded_file.read().decode("utf-8")
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def _extract_from_uploaded_pdf(self, uploaded_file) -> str:
        """Extract text from an uploaded PDF file."""
        try:
            from pypdf import PdfReader
            import io

            reader = PdfReader(io.BytesIO(uploaded_file.read()))
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            raise RuntimeError(f"Error extracting PDF: {str(e)}")

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.

        Args:
            text: The text to chunk.

        Returns:
            List of text chunks.
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap

        # Filter out empty chunks
        chunks = [c for c in chunks if c]
        print(f"Split text into {len(chunks)} chunks")
        return chunks

    def process_file(self, file_path: str) -> List[str]:
        """
        Process a file and return text chunks.

        Args:
            file_path: Path to the file.

        Returns:
            List of text chunks.
        """
        text = self.extract_text_from_file(file_path)
        return self.chunk_text(text)

    def process_uploaded_file(self, uploaded_file) -> List[str]:
        """
        Process an uploaded file and return text chunks.

        Args:
            uploaded_file: Streamlit uploaded file object.

        Returns:
            List of text chunks.
        """
        text = self.extract_text_from_uploaded_file(uploaded_file)
        return self.chunk_text(text)
