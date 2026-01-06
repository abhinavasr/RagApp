"""
Vision AI-based PDF and image processing using multimodal LLMs
"""
import os
import io
import base64
from typing import List, Tuple, Optional
import fitz  # PyMuPDF
from PIL import Image
import pdfplumber
import ollama


class VisionPDFProcessor:
    """
    Extract text and understand images from PDFs using vision-capable AI models
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200,
                 use_vision: bool = True, vision_model: str = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_vision = use_vision

        # Vision model configuration
        self.vision_model = vision_model or os.getenv('OLLAMA_VISION_MODEL', 'llava:7b')
        self.ollama_host = os.getenv('OLLAMA_HOST', 'localhost:11434')
        self.client = ollama.Client(host=f"http://{self.ollama_host}")

        print(f"Vision AI Processor initialized")
        print(f"  Vision model: {self.vision_model}")
        print(f"  Vision processing: {'Enabled' if use_vision else 'Disabled'}")

    def image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string"""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode()

    def describe_image_with_vision_model(self, image: Image.Image, context: str = "") -> str:
        """
        Use vision AI model to understand and describe image content
        """
        try:
            # Prepare the prompt
            prompt = """Analyze this image and extract all visible text and information.
Describe:
1. Any text content (exact words, numbers, labels)
2. Visual elements (charts, diagrams, tables, graphs)
3. Key information and data
4. Relationships and layout

Provide a detailed description that would be useful for document search and retrieval."""

            if context:
                prompt = f"Context: This image is from page {context}\n\n" + prompt

            # Convert image to bytes
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='PNG')
            img_byte_arr = img_byte_arr.getvalue()

            # Call vision model
            response = self.client.generate(
                model=self.vision_model,
                prompt=prompt,
                images=[img_byte_arr]
            )

            return response['response']

        except Exception as e:
            print(f"  Error describing image with vision model: {e}")
            return "[Image content - could not be processed]"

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
                    else:
                        # Empty page - might be image-only
                        pages_text.append((page_num, ""))
        except Exception as e:
            print(f"Error extracting text with pdfplumber: {e}")
        return pages_text

    def extract_images_from_pdf(self, pdf_path: str) -> List[Tuple[int, Image.Image]]:
        """
        Extract embedded images from PDF using PyMuPDF
        Returns list of tuples: (page_number, PIL Image)
        """
        images = []
        try:
            pdf_document = fitz.open(pdf_path)
            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                image_list = page.get_images(full=True)

                for img in image_list:
                    xref = img[0]
                    base_image = pdf_document.extract_image(xref)
                    image_bytes = base_image["image"]

                    # Convert to PIL Image
                    try:
                        image = Image.open(io.BytesIO(image_bytes))
                        # Skip very small images (likely logos/icons)
                        if image.width > 100 and image.height > 100:
                            images.append((page_num + 1, image))
                    except Exception as e:
                        print(f"  Error loading image: {e}")

            pdf_document.close()
        except Exception as e:
            print(f"Error extracting images: {e}")

        return images

    def render_page_as_image(self, pdf_path: str, page_num: int) -> Optional[Image.Image]:
        """
        Render a PDF page as an image (useful for scanned PDFs)
        """
        try:
            pdf_document = fitz.open(pdf_path)
            page = pdf_document[page_num - 1]  # 0-indexed

            # Render page to image
            pix = page.get_pixmap(dpi=200)
            img_data = pix.tobytes("png")

            # Convert to PIL Image
            image = Image.open(io.BytesIO(img_data))
            pdf_document.close()

            return image

        except Exception as e:
            print(f"Error rendering page {page_num} as image: {e}")
            return None

    def is_scanned_pdf(self, pdf_path: str, threshold: float = 0.3) -> bool:
        """
        Detect if PDF is scanned (has little extractable text)
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = min(5, len(pdf.pages))  # Check first 5 pages
                pages_with_text = 0

                for i in range(total_pages):
                    text = pdf.pages[i].extract_text()
                    if text and len(text.strip()) > 100:
                        pages_with_text += 1

                return (pages_with_text / total_pages) < threshold

        except Exception as e:
            print(f"Error checking if PDF is scanned: {e}")
            return False

    def process_pdf_with_vision(self, pdf_path: str) -> List[Tuple[int, str]]:
        """
        Process PDF using vision AI for pages and images
        Returns list of tuples: (page_number, combined_text)
        """
        print(f"Processing PDF with Vision AI: {os.path.basename(pdf_path)}")

        # First, extract regular text
        pages_text = self.extract_text_pdfplumber(pdf_path)

        # Check if it's a scanned PDF
        is_scanned = self.is_scanned_pdf(pdf_path)

        if is_scanned and self.use_vision:
            print("  Detected scanned PDF - using Vision AI for all pages")
            enhanced_pages = []

            for page_num, text in pages_text:
                if not text or len(text.strip()) < 50:
                    # Process entire page as image
                    print(f"  Processing page {page_num} with Vision AI...")
                    page_image = self.render_page_as_image(pdf_path, page_num)
                    if page_image:
                        vision_text = self.describe_image_with_vision_model(
                            page_image, f"page {page_num}"
                        )
                        enhanced_pages.append((page_num, vision_text))
                    else:
                        enhanced_pages.append((page_num, text))
                else:
                    enhanced_pages.append((page_num, text))

            return enhanced_pages

        # For regular PDFs, extract and process embedded images
        if self.use_vision:
            print("  Extracting and analyzing embedded images with Vision AI...")
            images = self.extract_images_from_pdf(pdf_path)

            # Process images with vision model
            image_descriptions = {}
            for page_num, image in images:
                print(f"  Analyzing image on page {page_num}...")
                description = self.describe_image_with_vision_model(
                    image, f"page {page_num}"
                )
                if page_num not in image_descriptions:
                    image_descriptions[page_num] = []
                image_descriptions[page_num].append(description)

            # Combine text with image descriptions
            enhanced_pages = []
            for page_num, text in pages_text:
                combined_text = text

                if page_num in image_descriptions:
                    combined_text += "\n\n[Visual Content Analysis]\n"
                    combined_text += "\n\n".join(image_descriptions[page_num])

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
            end = start + self.chunk_size
            chunk = text[start:end]

            if end < text_length:
                # Try to break at sentence boundary
                last_period = chunk.rfind('. ')
                last_newline = chunk.rfind('\n')
                last_break = max(last_period, last_newline)

                if last_break > self.chunk_size * 0.5:
                    chunk = chunk[:last_break + 1]
                    end = start + last_break + 1

            chunks.append(chunk.strip())
            start = end - self.chunk_overlap

        return chunks

    def process_pdf(self, pdf_path: str) -> List[Tuple[str, int]]:
        """
        Main entry point: Process PDF and return chunks with page numbers
        Uses vision AI for images and scanned documents
        Returns list of tuples: (chunk_text, page_number)
        """
        # Extract and enhance text with vision AI
        pages = self.process_pdf_with_vision(pdf_path)

        all_chunks = []
        for page_num, page_text in pages:
            chunks = self.chunk_text(page_text)
            for chunk in chunks:
                if chunk.strip():
                    all_chunks.append((chunk, page_num))

        print(f"  Extracted {len(all_chunks)} chunks from document")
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
