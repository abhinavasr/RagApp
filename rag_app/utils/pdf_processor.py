"""
PDF processing and text extraction utilities
"""
import os
from typing import List, Tuple
import PyPDF2
import pdfplumber


class PDFProcessor:
    """Extract text from PDF files"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text_pypdf2(self, pdf_path: str) -> List[Tuple[int, str]]:
        """
        Extract text from PDF using PyPDF2
        Returns list of tuples: (page_number, text)
        """
        pages_text = []
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages, start=1):
                    text = page.extract_text()
                    if text.strip():
                        pages_text.append((page_num, text))
        except Exception as e:
            print(f"Error extracting text with PyPDF2: {e}")
        return pages_text

    def extract_text_pdfplumber(self, pdf_path: str) -> List[Tuple[int, str]]:
        """
        Extract text from PDF using pdfplumber (better quality)
        Returns list of tuples: (page_number, text)
        """
        pages_text = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text()
                    if text and text.strip():
                        pages_text.append((page_num, text))
        except Exception as e:
            print(f"Error extracting text with pdfplumber: {e}")
        return pages_text

    def extract_text(self, pdf_path: str, method: str = 'pdfplumber') -> List[Tuple[int, str]]:
        """
        Extract text from PDF using specified method
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        if method == 'pdfplumber':
            return self.extract_text_pdfplumber(pdf_path)
        else:
            return self.extract_text_pypdf2(pdf_path)

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks
        """
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            # Get chunk
            end = start + self.chunk_size
            chunk = text[start:end]

            # Try to break at sentence or word boundary
            if end < text_length:
                # Look for sentence ending
                last_period = chunk.rfind('. ')
                last_newline = chunk.rfind('\n')
                last_break = max(last_period, last_newline)

                if last_break > self.chunk_size * 0.5:  # At least 50% of chunk size
                    chunk = chunk[:last_break + 1]
                    end = start + last_break + 1

            chunks.append(chunk.strip())

            # Move start position with overlap
            start = end - self.chunk_overlap

        return chunks

    def process_pdf(self, pdf_path: str) -> List[Tuple[str, int]]:
        """
        Process PDF and return chunks with page numbers
        Returns list of tuples: (chunk_text, page_number)
        """
        # Extract text from all pages
        pages = self.extract_text(pdf_path)

        all_chunks = []
        for page_num, page_text in pages:
            # Split page into chunks
            chunks = self.chunk_text(page_text)
            for chunk in chunks:
                if chunk.strip():
                    all_chunks.append((chunk, page_num))

        return all_chunks

    def process_text_file(self, text_path: str) -> List[str]:
        """
        Process plain text file and return chunks
        """
        if not os.path.exists(text_path):
            raise FileNotFoundError(f"Text file not found: {text_path}")

        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read()

        return self.chunk_text(text)
