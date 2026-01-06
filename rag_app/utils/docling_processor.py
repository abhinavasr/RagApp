"""
Advanced PDF processing using Docling for layout-aware parsing
Preserves tables, headings, and structure for better RAG performance
"""
import os
from typing import List, Tuple, Optional
from pathlib import Path
import markdown

try:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False
    print("Warning: Docling not available. Install with: pip install docling")


class DoclingProcessor:
    """Process PDFs using Docling for better structure preservation"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if not DOCLING_AVAILABLE:
            raise ImportError("Docling is required. Install with: pip install docling")

        # Initialize Docling converter with optimized settings
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True  # Enable OCR for scanned PDFs
        pipeline_options.do_table_structure = True  # Preserve table structure

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: pipeline_options
            }
        )

    def extract_text_with_structure(self, pdf_path: str) -> List[Tuple[str, int, dict]]:
        """
        Extract text from PDF preserving structure
        Returns list of tuples: (text_chunk, page_number, metadata)
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        print(f"Processing PDF with Docling: {pdf_path}")

        # Convert PDF to structured document
        result = self.converter.convert(pdf_path)
        doc = result.document

        # Export to markdown to preserve structure
        markdown_text = doc.export_to_markdown()

        # Parse the markdown to extract structured chunks
        chunks_with_metadata = []

        # Split into pages if page information is available
        if hasattr(doc, 'pages') and doc.pages:
            for page_num, page in enumerate(doc.pages, start=1):
                page_text = self._extract_page_markdown(page)

                if page_text.strip():
                    # Extract metadata (headings, table indicators, etc.)
                    metadata = self._extract_metadata(page_text, page)
                    chunks_with_metadata.append((page_text, page_num, metadata))
        else:
            # Fallback: treat entire document as single page
            metadata = self._extract_metadata(markdown_text, None)
            chunks_with_metadata.append((markdown_text, 1, metadata))

        return chunks_with_metadata

    def _extract_page_markdown(self, page) -> str:
        """Extract markdown from a single page"""
        try:
            # Try to get page markdown
            if hasattr(page, 'export_to_markdown'):
                return page.export_to_markdown()
            elif hasattr(page, 'text'):
                return page.text
            else:
                return str(page)
        except Exception as e:
            print(f"Warning: Error extracting page markdown: {e}")
            return ""

    def _extract_metadata(self, text: str, page=None) -> dict:
        """
        Extract metadata from text/page for better context
        Returns dict with heading levels, has_tables, etc.
        """
        metadata = {
            'has_tables': False,
            'has_headings': False,
            'heading_level': None,
            'is_list': False,
        }

        # Detect markdown elements
        if '|' in text and '---' in text:
            metadata['has_tables'] = True

        if text.strip().startswith('#'):
            metadata['has_headings'] = True
            # Count heading level
            heading_level = len(text.split()[0])
            metadata['heading_level'] = heading_level

        if text.strip().startswith(('-', '*', '1.')):
            metadata['is_list'] = True

        return metadata

    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> List[Tuple[str, dict]]:
        """
        Split text into overlapping chunks while preserving context
        Returns list of (chunk_text, metadata) tuples
        """
        chunks_with_meta = []

        # Split by headings first to preserve context
        sections = self._split_by_headings(text)

        for section_text, section_heading in sections:
            # Create chunks within each section
            section_chunks = self._chunk_section(section_text)

            for chunk in section_chunks:
                # Create metadata for this chunk
                chunk_metadata = metadata.copy() if metadata else {}
                chunk_metadata['section_heading'] = section_heading
                chunks_with_meta.append((chunk, chunk_metadata))

        return chunks_with_meta

    def _split_by_headings(self, text: str) -> List[Tuple[str, str]]:
        """
        Split text by markdown headings to preserve document structure
        Returns list of (section_text, heading) tuples
        """
        sections = []
        current_section = []
        current_heading = "Introduction"

        for line in text.split('\n'):
            if line.strip().startswith('#'):
                # Save previous section
                if current_section:
                    sections.append(('\n'.join(current_section), current_heading))

                # Start new section
                current_heading = line.strip('#').strip()
                current_section = [line]
            else:
                current_section.append(line)

        # Add last section
        if current_section:
            sections.append(('\n'.join(current_section), current_heading))

        return sections if sections else [(text, "Content")]

    def _chunk_section(self, text: str) -> List[str]:
        """
        Split a section into chunks with overlap
        """
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            # Get chunk
            end = start + self.chunk_size
            chunk = text[start:end]

            # Try to break at sentence or paragraph boundary
            if end < text_length:
                # Look for paragraph break first
                last_paragraph = chunk.rfind('\n\n')
                if last_paragraph > self.chunk_size * 0.3:
                    chunk = chunk[:last_paragraph + 2]
                    end = start + last_paragraph + 2
                else:
                    # Look for sentence ending
                    last_period = chunk.rfind('. ')
                    last_newline = chunk.rfind('\n')
                    last_break = max(last_period, last_newline)

                    if last_break > self.chunk_size * 0.5:
                        chunk = chunk[:last_break + 1]
                        end = start + last_break + 1

            if chunk.strip():
                chunks.append(chunk.strip())

            # Move start position with overlap
            start = end - self.chunk_overlap

        return chunks

    def process_pdf(self, pdf_path: str) -> List[Tuple[str, int, dict]]:
        """
        Process PDF and return chunks with page numbers and metadata
        Returns list of tuples: (chunk_text, page_number, metadata)
        """
        # Extract structured text
        pages_with_metadata = self.extract_text_with_structure(pdf_path)

        all_chunks = []

        for page_text, page_num, page_metadata in pages_with_metadata:
            # Chunk the page text while preserving structure
            chunks_with_meta = self.chunk_text(page_text, page_metadata)

            for chunk_text, chunk_metadata in chunks_with_meta:
                if chunk_text.strip():
                    all_chunks.append((chunk_text, page_num, chunk_metadata))

        print(f"Extracted {len(all_chunks)} structured chunks from PDF")
        return all_chunks

    def process_text_file(self, text_path: str) -> List[Tuple[str, dict]]:
        """
        Process plain text file and return chunks with metadata
        """
        if not os.path.exists(text_path):
            raise FileNotFoundError(f"Text file not found: {text_path}")

        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read()

        return self.chunk_text(text, {})
