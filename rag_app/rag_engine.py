"""
RAG (Retrieval Augmented Generation) Engine
Combines document retrieval with LLM generation
"""
import os
import shutil
from typing import List, Tuple, Optional, Dict
from pathlib import Path
from tqdm import tqdm

from .db import DatabaseManager, Document, DocumentChunk
from .utils import PDFProcessor, EmbeddingGenerator, VectorSearch
from .utils.vision_processor import VisionPDFProcessor
from .models import OllamaClient


class RAGEngine:
    """Main RAG engine for document processing and querying"""

    def __init__(self):
        # Initialize components
        self.db = DatabaseManager()

        # Check if vision AI should be used
        use_vision = os.getenv('USE_VISION_AI', 'false').lower() == 'true'

        if use_vision:
            print("Initializing with Vision AI support")
            self.pdf_processor = VisionPDFProcessor(
                chunk_size=int(os.getenv('CHUNK_SIZE', 1000)),
                chunk_overlap=int(os.getenv('CHUNK_OVERLAP', 200)),
                use_vision=True
            )
        else:
            print("Initializing with standard PDF processing")
            self.pdf_processor = PDFProcessor(
                chunk_size=int(os.getenv('CHUNK_SIZE', 1000)),
                chunk_overlap=int(os.getenv('CHUNK_OVERLAP', 200))
            )

        self.embedding_generator = EmbeddingGenerator()
        self.llm_client = OllamaClient()
        self.vector_search = VectorSearch()

        # Documents directory
        self.docs_dir = os.getenv('DOCUMENTS_DIR', './documents')
        os.makedirs(self.docs_dir, exist_ok=True)

    def initialize(self) -> bool:
        """Initialize database connection and create tables"""
        print("Initializing RAG Engine...")
        if not self.db.connect():
            print("✗ Failed to connect to database")
            return False

        print("✓ Database connected")

        if not self.db.create_tables():
            print("✗ Failed to create database tables")
            return False

        print("✓ Database tables ready")

        if not self.llm_client.test_connection():
            print("✗ Failed to connect to Ollama")
            return False

        print("✓ RAG Engine initialized successfully")
        return True

    def add_document(self, file_path: str, file_type: str = 'pdf') -> Optional[int]:
        """
        Add a document to the system

        Args:
            file_path: Path to the document file
            file_type: Type of file ('pdf' or 'txt')

        Returns:
            Document ID if successful, None otherwise
        """
        if not os.path.exists(file_path):
            print(f"✗ File not found: {file_path}")
            return None

        filename = os.path.basename(file_path)
        print(f"\nProcessing document: {filename}")

        # Copy file to documents directory
        dest_path = os.path.join(self.docs_dir, filename)
        shutil.copy2(file_path, dest_path)

        # Add document to database
        doc = self.db.add_document(filename, dest_path, file_type)
        if not doc:
            print("✗ Failed to add document to database")
            return None

        print(f"✓ Document added with ID: {doc.id}")

        # Process document based on type
        if file_type.lower() == 'pdf':
            chunks = self.pdf_processor.process_pdf(file_path)
        elif file_type.lower() in ['txt', 'text']:
            text_chunks = self.pdf_processor.process_text_file(file_path)
            chunks = [(chunk, None) for chunk in text_chunks]
        else:
            print(f"✗ Unsupported file type: {file_type}")
            return None

        print(f"✓ Extracted {len(chunks)} chunks from document")

        # Generate embeddings and store chunks
        print("Generating embeddings...")
        for idx, (chunk_text, page_num) in enumerate(tqdm(chunks, desc="Processing chunks")):
            embedding = self.embedding_generator.generate_embedding(chunk_text)
            self.db.add_chunk(doc.id, idx, chunk_text, embedding, page_num)

        # Update total chunk count
        self.db.update_document_chunk_count(doc.id, len(chunks))

        print(f"✓ Document processed successfully")
        return doc.id

    def search_documents(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant document chunks based on query

        Args:
            query: Search query
            top_k: Number of top results to return

        Returns:
            List of dictionaries with chunk info and similarity scores
        """
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)

        # Get all chunks from database
        all_chunks = self.db.get_all_chunks()

        if not all_chunks:
            return []

        # Prepare embeddings for similarity search
        chunk_embeddings = []
        for chunk in all_chunks:
            embedding = self.vector_search.parse_embedding_string(chunk.embedding)
            if embedding:
                chunk_embeddings.append((chunk.id, embedding))

        # Perform similarity search
        results = self.vector_search.cosine_similarity_search(
            query_embedding, chunk_embeddings, top_k
        )

        # Prepare result documents
        search_results = []
        session = self.db.get_session()
        try:
            for chunk_id, score in results:
                chunk = session.query(DocumentChunk).filter(DocumentChunk.id == chunk_id).first()
                if chunk:
                    doc = session.query(Document).filter(Document.id == chunk.document_id).first()
                    search_results.append({
                        'chunk_id': chunk.id,
                        'document_id': doc.id,
                        'filename': doc.filename,
                        'filepath': doc.filepath,
                        'content': chunk.content,
                        'page_number': chunk.page_number,
                        'similarity_score': score
                    })
        finally:
            session.close()

        return search_results

    def query(self, question: str, top_k: int = 5, stream: bool = True) -> Tuple[str, List[Dict]]:
        """
        Query the RAG system with a question

        Args:
            question: User's question
            top_k: Number of relevant chunks to retrieve
            stream: Whether to stream the response

        Returns:
            Tuple of (answer, list of source documents)
        """
        print(f"\n🔍 Searching for relevant documents...")

        # Search for relevant chunks
        search_results = self.search_documents(question, top_k)

        if not search_results:
            print("⚠ No relevant documents found")
            answer = self.llm_client.generate_simple_response(question, stream=stream)
            return answer, []

        print(f"✓ Found {len(search_results)} relevant chunks")

        # Extract context from search results
        context = [result['content'] for result in search_results]

        # Generate response using LLM
        print(f"\n🤖 Generating answer...\n")
        answer = self.llm_client.generate_response(question, context, stream=stream)

        return answer, search_results

    def list_documents(self) -> List[Document]:
        """List all documents in the system"""
        return self.db.get_all_documents()

    def get_document_info(self, doc_id: int) -> Optional[Document]:
        """Get information about a specific document"""
        return self.db.get_document_by_id(doc_id)
