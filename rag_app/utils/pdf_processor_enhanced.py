"""
Enhanced PDF processing with OCR and image extraction
"""
import os
from typing import List, Tuple, Optional
import PyPDF2
import pdfplumber
import fitz  # PyMuPDF
from pdf2image import convert_from_path
import pytesseract
from PIL import Image
import io


class EnhancedPDFProcessor:
    """Extract text from PDF files including OCR for images and scanned documents"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, use_ocr: bool = True):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_ocr = use_ocr

    def extract_text_pdfplumber(self, pdf_path: str) -> List[Tuple[int, str]]:
        """
        Extract text from PDF using pdfplumber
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

    def extract_images_from_pdf(self, pdf_path: str) -> List[Tuple[int, Image.Image]]:
        """
        Extract images from PDF using PyMuPDF
        Returns list of tuples: (page_number, PIL Image)
        """
        images = []
        try:
            pdf_document = fitz.open(pdf_path)
            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                image_list = page.get_images(full=True)

                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = pdf_document.extract_image(xref)
                    image_bytes = base_image["image"]

                    # Convert to PIL Image
                    image = Image.open(io.BytesIO(image_bytes))
                    images.append((page_num + 1, image))

            pdf_document.close()
        except Exception as e:
            print(f"Error extracting images: {e}")

        return images

    def ocr_image(self, image: Image.Image) -> str:
        """
        Perform OCR on an image using Tesseract
        """
        try:
            text = pytesseract.image_to_string(image, lang='eng')
            return text.strip()
        except Exception as e:
            print(f"OCR error: {e}")
            return ""

    def ocr_scanned_pdf(self, pdf_path: str) -> List[Tuple[int, str]]:
        """
        Perform OCR on scanned PDF (convert pages to images first)
        Returns list of tuples: (page_number, text)
        """
        pages_text = []
        try:
            print(f"  Converting PDF to images for OCR...")
            # Convert PDF pages to images
            images = convert_from_path(pdf_path, dpi=300)

            for page_num, image in enumerate(images, start=1):
                print(f"  OCR on page {page_num}...")
                text = self.ocr_image(image)
                if text:
                    pages_text.append((page_num, text))

        except Exception as e:
            print(f"Error during OCR of scanned PDF: {e}")

        return pages_text

    def is_scanned_pdf(self, pdf_path: str, threshold: float = 0.5) -> bool:
        """
        Detect if PDF is scanned (has little extractable text)
        Returns True if scanned, False if text-based
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)
                pages_with_text = 0

                # Sample first 5 pages or all pages if less
                sample_size = min(5, total_pages)

                for i in range(sample_size):
                    text = pdf.pages[i].extract_text()
                    if text and len(text.strip()) > 50:  # At least 50 chars
                        pages_with_text += 1

                # If less than threshold have text, it's likely scanned
                return (pages_with_text / sample_size) < threshold

        except Exception as e:
            print(f"Error checking if PDF is scanned: {e}")
            return False

    def extract_text_with_ocr(self, pdf_path: str) -> List[Tuple[int, str]]:
        """
        Extract text from PDF with OCR fallback for images and scanned documents
        """
        print(f"Analyzing PDF: {os.path.basename(pdf_path)}")

        # First, try regular text extraction
        pages_text = self.extract_text_pdfplumber(pdf_path)

        if not pages_text or self.is_scanned_pdf(pdf_path):
            print("  Detected scanned PDF or no text found. Using OCR...")
            pages_text = self.ocr_scanned_pdf(pdf_path)
            return pages_text

        # For text-based PDFs, also extract text from embedded images
        if self.use_ocr:
            print("  Extracting text from embedded images...")
            images = self.extract_images_from_pdf(pdf_path)

            # Create a dict to append OCR text to corresponding pages
            image_texts = {}
            for page_num, image in images:
                ocr_text = self.ocr_image(image)
                if ocr_text:
                    if page_num not in image_texts:
                        image_texts[page_num] = []
                    image_texts[page_num].append(ocr_text)

            # Append image text to page text
            enhanced_pages = []
            for page_num, text in pages_text:
                combined_text = text
                if page_num in image_texts:
                    combined_text += "\n\n[Image Text]\n" + "\n".join(image_texts[page_num])
                enhanced_pages.append((page_num, combined_text))

            return enhanced_pages

        return pages_text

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
        Includes OCR for images and scanned documents
        Returns list of tuples: (chunk_text, page_number)
        """
        # Extract text from all pages (with OCR if needed)
        pages = self.extract_text_with_ocr(pdf_path)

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
