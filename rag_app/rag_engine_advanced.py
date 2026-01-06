"""
Advanced RAG (Retrieval Augmented Generation) Engine
Implements Google Gemini File Search-like capabilities using self-hosted models

Features:
- Layout-aware PDF parsing with Docling
- Hybrid search (Vector + BM25)
- Two-stage retrieval with reranking
- Automatic citations and grounding
- Persistent vector storage with Qdrant
"""
import os
import shutil
from typing import List, Tuple, Optional, Dict
from pathlib import Path
from tqdm import tqdm

from .db import DatabaseManager, Document, DocumentChunk
from .db.qdrant_store import QdrantVectorStore
from .utils import (
    PDFProcessor,
    DoclingProcessor,
    EmbeddingGenerator,
    VectorSearch,
    HybridSearch,
    TwoStageRetrieval
)
from .models import OllamaClient


class AdvancedRAGEngine:
    """
    Advanced RAG engine with Google Gemini File Search-like capabilities
    """

    def __init__(self):
        # Initialize database for metadata
        self.db = DatabaseManager()

        # Initialize Qdrant vector store
        self.qdrant = QdrantVectorStore()

        # Check if Docling should be used
        use_docling = os.getenv('USE_DOCLING', 'true').lower() == 'true'

        if use_docling:
            try:
                print("Initializing with Docling (layout-aware PDF processing)")
                self.pdf_processor = DoclingProcessor(
                    chunk_size=int(os.getenv('CHUNK_SIZE', 1000)),
                    chunk_overlap=int(os.getenv('CHUNK_OVERLAP', 200))
                )
            except ImportError:
                print("Docling not available, falling back to standard PDF processing")
                use_docling = False

        if not use_docling:
            print("Initializing with standard PDF processing")
            self.pdf_processor = PDFProcessor(
                chunk_size=int(os.getenv('CHUNK_SIZE', 1000)),
                chunk_overlap=int(os.getenv('CHUNK_OVERLAP', 200))
            )

        # Initialize embeddings
        self.embedding_generator = EmbeddingGenerator()

        # Initialize LLM client
        self.llm_client = OllamaClient()

        # Initialize hybrid search
        self.hybrid_search = HybridSearch()

        # Initialize two-stage retrieval with reranking
        self.two_stage_retrieval = TwoStageRetrieval()

        # Documents directory
        self.docs_dir = os.getenv('DOCUMENTS_DIR', './documents')
        os.makedirs(self.docs_dir, exist_ok=True)

    def initialize(self) -> bool:
        """Initialize all components"""
        print("\n" + "="*60)
        print("Initializing Advanced RAG Engine")
        print("="*60)

        # Connect to PostgreSQL for metadata
        print("\n[1/4] Connecting to PostgreSQL...")
        if not self.db.connect():
            print("✗ Failed to connect to database")
            return False
        print("✓ PostgreSQL connected")

        if not self.db.create_tables():
            print("✗ Failed to create database tables")
            return False
        print("✓ Database tables ready")

        # Connect to Qdrant for vectors
        print("\n[2/4] Connecting to Qdrant...")
        if not self.qdrant.connect():
            print("✗ Failed to connect to Qdrant")
            return False
        print("✓ Qdrant connected")

        # Test Ollama connection
        print("\n[3/4] Connecting to Ollama...")
        if not self.llm_client.test_connection():
            print("✗ Failed to connect to Ollama")
            return False
        print("✓ Ollama connected")

        # Index existing documents for BM25
        print("\n[4/4] Initializing hybrid search...")
        self._rebuild_bm25_index()
        print("✓ Hybrid search initialized")

        print("\n" + "="*60)
        print("✓ Advanced RAG Engine initialized successfully")
        print("="*60 + "\n")

        return True

    def _rebuild_bm25_index(self):
        """Rebuild BM25 index from existing chunks"""
        all_chunks = self.db.get_all_chunks()

        if all_chunks:
            documents = [(chunk.id, chunk.content) for chunk in all_chunks]
            self.hybrid_search.index_documents(documents)
            print(f"  Indexed {len(documents)} chunks for BM25 search")

    def add_document(self, file_path: str, file_type: str = 'pdf') -> Optional[int]:
        """
        Add a document to the system with advanced processing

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
        print(f"\n{'='*60}")
        print(f"Processing document: {filename}")
        print('='*60)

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
        print("\nExtracting and chunking text...")

        if file_type.lower() == 'pdf':
            if isinstance(self.pdf_processor, DoclingProcessor):
                # Docling returns (chunk, page_num, metadata)
                chunks_data = self.pdf_processor.process_pdf(file_path)
            else:
                # Standard processor returns (chunk, page_num)
                chunks_data = [(chunk, page, {}) for chunk, page in
                               self.pdf_processor.process_pdf(file_path)]
        elif file_type.lower() in ['txt', 'text']:
            if isinstance(self.pdf_processor, DoclingProcessor):
                chunks_data = self.pdf_processor.process_text_file(file_path)
                chunks_data = [(chunk, None, meta) for chunk, meta in chunks_data]
            else:
                text_chunks = self.pdf_processor.process_text_file(file_path)
                chunks_data = [(chunk, None, {}) for chunk in text_chunks]
        else:
            print(f"✗ Unsupported file type: {file_type}")
            return None

        print(f"✓ Extracted {len(chunks_data)} chunks")

        # Generate embeddings and store chunks
        print("\nGenerating embeddings and storing...")

        chunk_ids = []
        embeddings = []
        contents = []
        doc_ids = []
        filenames = []
        page_numbers = []
        metadata_list = []

        for idx, chunk_data in enumerate(tqdm(chunks_data, desc="Processing chunks")):
            chunk_text, page_num, metadata = chunk_data

            # Generate embedding
            embedding = self.embedding_generator.generate_embedding(chunk_text)

            # Store in PostgreSQL
            self.db.add_chunk(doc.id, idx, chunk_text, embedding, page_num)

            # Prepare for Qdrant batch insert
            # Get the chunk ID (it should be doc.id * 10000 + idx approximately)
            # We'll need to query to get the actual ID
            session = self.db.get_session()
            try:
                chunk_obj = session.query(DocumentChunk).filter(
                    DocumentChunk.document_id == doc.id,
                    DocumentChunk.chunk_index == idx
                ).first()

                if chunk_obj:
                    chunk_ids.append(chunk_obj.id)
                    embeddings.append(embedding)
                    contents.append(chunk_text)
                    doc_ids.append(doc.id)
                    filenames.append(filename)
                    page_numbers.append(page_num)
                    metadata_list.append(metadata)
            finally:
                session.close()

        # Batch insert into Qdrant
        if chunk_ids:
            print("\nStoring vectors in Qdrant...")
            self.qdrant.add_chunks(
                chunk_ids=chunk_ids,
                embeddings=embeddings,
                contents=contents,
                document_ids=doc_ids,
                filenames=filenames,
                page_numbers=page_numbers,
                metadata_list=metadata_list
            )

        # Update total chunk count
        self.db.update_document_chunk_count(doc.id, len(chunks_data))

        # Rebuild BM25 index with new chunks
        print("\nUpdating BM25 index...")
        self._rebuild_bm25_index()

        print(f"\n✓ Document processed successfully")
        print('='*60 + '\n')

        return doc.id

    def search_documents(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant document chunks using hybrid search and reranking

        Args:
            query: Search query
            top_k: Number of top results to return (after reranking)

        Returns:
            List of dictionaries with chunk info and similarity scores
        """
        print(f"\n🔍 Performing advanced search...")

        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)

        # Stage 1: Hybrid search (retrieve top 50)
        top_k_retrieval = int(os.getenv('TOP_K_RETRIEVAL', 50))

        # Search in Qdrant
        qdrant_results = self.qdrant.search(query_embedding, top_k_retrieval)

        if not qdrant_results:
            print("⚠ No results found")
            return []

        # Convert Qdrant results to standard format
        initial_results = []
        for chunk_id, score, payload in qdrant_results:
            initial_results.append({
                'chunk_id': chunk_id,
                'document_id': payload['document_id'],
                'filename': payload['filename'],
                'content': payload['content'],
                'page_number': payload.get('page_number'),
                'similarity_score': score,
                'filepath': None  # Will be populated from DB if needed
            })

        print(f"  Initial retrieval: {len(initial_results)} candidates")

        # Stage 2: Reranking (get top k)
        reranked_results = self.two_stage_retrieval.retrieve_and_rerank(
            query,
            initial_results
        )

        # Add filepath information
        session = self.db.get_session()
        try:
            for result in reranked_results:
                doc = session.query(Document).filter(
                    Document.id == result['document_id']
                ).first()
                if doc:
                    result['filepath'] = doc.filepath
        finally:
            session.close()

        print(f"✓ Returning {len(reranked_results)} results\n")

        return reranked_results[:top_k]

    def query(self, question: str, top_k: int = 5, stream: bool = True) -> Tuple[str, List[Dict]]:
        """
        Query the RAG system with automatic grounding and citations

        Args:
            question: User's question
            top_k: Number of relevant chunks to use
            stream: Whether to stream the response

        Returns:
            Tuple of (answer, list of source documents)
        """
        print(f"\n{'='*60}")
        print(f"Query: {question}")
        print('='*60)

        # Search for relevant chunks
        search_results = self.search_documents(question, top_k)

        if not search_results:
            print("\n⚠ No relevant documents found")
            answer = self.llm_client.generate_simple_response(question, stream=stream)
            return answer, []

        # Extract context and sources for LLM
        context = [result['content'] for result in search_results]
        sources = [
            {
                'filename': result['filename'],
                'page_number': result.get('page_number', 'N/A'),
                'document_id': result['document_id']
            }
            for result in search_results
        ]

        # Generate response with citations
        print(f"\n🤖 Generating answer with citations...\n")
        answer = self.llm_client.generate_response(
            question,
            context=context,
            sources=sources,
            stream=stream
        )

        print(f"\n{'='*60}\n")

        return answer, search_results

    def list_documents(self) -> List[Document]:
        """List all documents in the system"""
        return self.db.get_all_documents()

    def get_document_info(self, doc_id: int) -> Optional[Document]:
        """Get information about a specific document"""
        return self.db.get_document_by_id(doc_id)

    def delete_document(self, doc_id: int) -> bool:
        """
        Delete a document and all its chunks

        Args:
            doc_id: Document ID to delete

        Returns:
            True if successful
        """
        try:
            # Delete from Qdrant
            self.qdrant.delete_document(doc_id)

            # Delete from PostgreSQL (cascades to chunks)
            session = self.db.get_session()
            try:
                doc = session.query(Document).filter(Document.id == doc_id).first()
                if doc:
                    # Delete file
                    if os.path.exists(doc.filepath):
                        os.remove(doc.filepath)

                    session.delete(doc)
                    session.commit()

                    # Rebuild BM25 index
                    self._rebuild_bm25_index()

                    print(f"✓ Document {doc_id} deleted successfully")
                    return True
            finally:
                session.close()

        except Exception as e:
            print(f"✗ Error deleting document: {e}")
            return False

        return False
