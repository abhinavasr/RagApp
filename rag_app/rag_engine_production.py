"""
Production-Grade RAG Engine with LlamaIndex and Agentic Capabilities
Implements Google File Search-level intelligence with:
- LlamaIndex for document management
- Sub-question query decomposition
- Metadata-rich nodes with citations
- 32k+ context window support
- Reasoning-based retrieval
"""
import os
import shutil
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
from tqdm import tqdm

try:
    from llama_index.core import (
        VectorStoreIndex,
        ServiceContext,
        StorageContext,
        SimpleDirectoryReader,
        Settings,
        Document as LlamaDocument
    )
    from llama_index.core.query_engine import SubQuestionQueryEngine
    from llama_index.core.tools import QueryEngineTool, ToolMetadata
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import NodeWithScore
    from llama_index.llms.ollama import Ollama
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.vector_stores.qdrant import QdrantVectorStore
    LLAMAINDEX_AVAILABLE = True
except ImportError:
    LLAMAINDEX_AVAILABLE = False
    print("Warning: LlamaIndex not available")

from qdrant_client import QdrantClient

from .db import DatabaseManager, Document, DocumentChunk
from .utils import DoclingProcessor, PDFProcessor


class ProductionRAGEngine:
    """
    Production-grade RAG engine with Google File Search capabilities
    Uses LlamaIndex for intelligent document understanding
    """

    def __init__(self):
        if not LLAMAINDEX_AVAILABLE:
            raise ImportError("LlamaIndex is required. Install with: pip install llama-index")

        # Initialize database for metadata
        self.db = DatabaseManager()

        # LlamaIndex components
        self.llm = None
        self.embed_model = None
        self.vector_store = None
        self.storage_context = None
        self.index = None
        self.query_engine = None
        self.sub_question_engine = None

        # Document processors
        use_docling = os.getenv('USE_DOCLING', 'true').lower() == 'true'
        if use_docling:
            try:
                self.pdf_processor = DoclingProcessor(
                    chunk_size=int(os.getenv('CHUNK_SIZE', 1000)),
                    chunk_overlap=int(os.getenv('CHUNK_OVERLAP', 200))
                )
            except ImportError:
                use_docling = False

        if not use_docling:
            self.pdf_processor = PDFProcessor(
                chunk_size=int(os.getenv('CHUNK_SIZE', 1000)),
                chunk_overlap=int(os.getenv('CHUNK_OVERLAP', 200))
            )

        # Documents directory
        self.docs_dir = os.getenv('DOCUMENTS_DIR', './documents')
        os.makedirs(self.docs_dir, exist_ok=True)

        # Configuration
        self.ollama_host = os.getenv('OLLAMA_HOST', 'localhost:11434')
        self.ollama_model = os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')
        self.ollama_embedding_model = os.getenv('OLLAMA_EMBEDDING_MODEL', 'nomic-embed-text')
        self.context_window = int(os.getenv('CONTEXT_WINDOW', 32768))

    def initialize(self) -> bool:
        """Initialize all components"""
        print("\n" + "="*70)
        print("Initializing Production RAG Engine (LlamaIndex + Agentic)")
        print("="*70)

        # Connect to PostgreSQL for metadata
        print("\n[1/5] Connecting to PostgreSQL...")
        if not self.db.connect():
            print("✗ Failed to connect to database")
            return False
        print("✓ PostgreSQL connected")

        if not self.db.create_tables():
            print("✗ Failed to create database tables")
            return False
        print("✓ Database tables ready")

        # Initialize LlamaIndex LLM
        print("\n[2/5] Initializing Ollama LLM...")
        try:
            self.llm = Ollama(
                model=self.ollama_model,
                base_url=f"http://{self.ollama_host}",
                temperature=0.1,
                request_timeout=120.0,
                context_window=self.context_window,  # 32k context
                additional_kwargs={
                    "num_ctx": self.context_window
                }
            )
            print(f"✓ LLM initialized: {self.ollama_model} (ctx: {self.context_window})")
        except Exception as e:
            print(f"✗ Failed to initialize LLM: {e}")
            return False

        # Initialize embeddings
        print("\n[3/5] Initializing Ollama Embeddings...")
        try:
            self.embed_model = OllamaEmbedding(
                model_name=self.ollama_embedding_model,
                base_url=f"http://{self.ollama_host}"
            )
            print(f"✓ Embeddings initialized: {self.ollama_embedding_model}")
        except Exception as e:
            print(f"✗ Failed to initialize embeddings: {e}")
            return False

        # Configure global settings
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model
        Settings.chunk_size = int(os.getenv('CHUNK_SIZE', 1000))
        Settings.chunk_overlap = int(os.getenv('CHUNK_OVERLAP', 200))

        # Initialize Qdrant vector store
        print("\n[4/5] Connecting to Qdrant...")
        try:
            qdrant_host = os.getenv('QDRANT_HOST', 'localhost')
            qdrant_port = int(os.getenv('QDRANT_PORT', 6333))
            collection_name = os.getenv('QDRANT_COLLECTION_NAME', 'rag_documents')

            client = QdrantClient(host=qdrant_host, port=qdrant_port)

            self.vector_store = QdrantVectorStore(
                client=client,
                collection_name=collection_name,
            )

            self.storage_context = StorageContext.from_defaults(
                vector_store=self.vector_store
            )

            print(f"✓ Qdrant connected: {qdrant_host}:{qdrant_port}")
        except Exception as e:
            print(f"✗ Failed to connect to Qdrant: {e}")
            return False

        # Try to load existing index
        print("\n[5/5] Loading vector index...")
        try:
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=self.vector_store,
                storage_context=self.storage_context
            )
            print("✓ Loaded existing index")
        except Exception as e:
            print(f"Creating new index (no existing index found)")
            self.index = VectorStoreIndex.from_documents(
                [],
                storage_context=self.storage_context
            )

        # Initialize query engines
        self._initialize_query_engines()

        print("\n" + "="*70)
        print("✓ Production RAG Engine initialized successfully")
        print("="*70 + "\n")

        return True

    def _initialize_query_engines(self):
        """Initialize standard and sub-question query engines"""
        # Standard query engine with citations
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=int(os.getenv('TOP_K_RERANK', 5)),
            response_mode="tree_summarize",
            verbose=True
        )

        # Sub-question query engine for complex reasoning
        query_engine_tools = [
            QueryEngineTool(
                query_engine=self.query_engine,
                metadata=ToolMetadata(
                    name="document_search",
                    description="Searches across all uploaded documents for relevant information. "
                                "Use this tool to find specific facts, data, or context from documents."
                )
            )
        ]

        self.sub_question_engine = SubQuestionQueryEngine.from_defaults(
            query_engine_tools=query_engine_tools,
            verbose=True
        )

    def add_document(self, file_path: str, file_type: str = 'pdf') -> Optional[int]:
        """
        Add a document with LlamaIndex processing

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
        print(f"\n{'='*70}")
        print(f"Processing document: {filename}")
        print('='*70)

        # Copy file to documents directory
        dest_path = os.path.join(self.docs_dir, filename)
        shutil.copy2(file_path, dest_path)

        # Add document to database
        doc = self.db.add_document(filename, dest_path, file_type)
        if not doc:
            print("✗ Failed to add document to database")
            return None

        print(f"✓ Document added with ID: {doc.id}")

        # Process document with Docling for structure preservation
        print("\nExtracting structured content...")

        if file_type.lower() == 'pdf':
            if isinstance(self.pdf_processor, DoclingProcessor):
                chunks_data = self.pdf_processor.process_pdf(file_path)
            else:
                chunks_data = [(chunk, page, {}) for chunk, page in
                               self.pdf_processor.process_pdf(file_path)]
        else:
            if isinstance(self.pdf_processor, DoclingProcessor):
                chunks_data = self.pdf_processor.process_text_file(file_path)
                chunks_data = [(chunk, None, meta) for chunk, meta in chunks_data]
            else:
                text_chunks = self.pdf_processor.process_text_file(file_path)
                chunks_data = [(chunk, None, {}) for chunk in text_chunks]

        print(f"✓ Extracted {len(chunks_data)} structured chunks")

        # Create LlamaIndex documents with rich metadata
        print("\nCreating LlamaIndex documents...")
        llama_documents = []

        for idx, chunk_data in enumerate(chunks_data):
            chunk_text, page_num, metadata = chunk_data

            # Create rich metadata for citations and grounding
            doc_metadata = {
                'document_id': doc.id,
                'filename': filename,
                'filepath': dest_path,
                'page_number': page_num if page_num else 'N/A',
                'chunk_index': idx,
                'file_type': file_type,
                **metadata  # Include structural metadata from Docling
            }

            # Create LlamaIndex document
            llama_doc = LlamaDocument(
                text=chunk_text,
                metadata=doc_metadata,
                id_=f"{doc.id}_{idx}"
            )

            llama_documents.append(llama_doc)

            # Also store in PostgreSQL for backward compatibility
            embedding = self.embed_model.get_text_embedding(chunk_text)
            self.db.add_chunk(doc.id, idx, chunk_text, embedding, page_num)

        # Add to vector index
        print(f"\nIndexing {len(llama_documents)} documents...")
        for llama_doc in tqdm(llama_documents, desc="Indexing"):
            self.index.insert(llama_doc)

        # Update total chunk count
        self.db.update_document_chunk_count(doc.id, len(chunks_data))

        print(f"\n✓ Document processed and indexed successfully")
        print('='*70 + '\n')

        return doc.id

    def query(
        self,
        question: str,
        use_sub_questions: bool = None,
        stream: bool = False
    ) -> Tuple[str, List[Dict]]:
        """
        Query with automatic reasoning and citations

        Args:
            question: User's question
            use_sub_questions: Use sub-question decomposition (auto-detect if None)
            stream: Whether to stream response

        Returns:
            Tuple of (answer, sources)
        """
        print(f"\n{'='*70}")
        print(f"Query: {question}")
        print('='*70)

        # Auto-detect if sub-questions needed (complex queries)
        if use_sub_questions is None:
            use_sub_questions = self._should_use_sub_questions(question)

        # Choose appropriate engine
        if use_sub_questions:
            print("\n🧠 Using Sub-Question Query Engine (Complex reasoning)...")
            engine = self.sub_question_engine
        else:
            print("\n🔍 Using Standard Query Engine...")
            engine = self.query_engine

        # Execute query
        try:
            response = engine.query(question)

            # Extract answer
            answer = str(response)

            # Extract sources with rich metadata
            sources = []
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    metadata = node.node.metadata
                    sources.append({
                        'document_id': metadata.get('document_id'),
                        'filename': metadata.get('filename'),
                        'page_number': metadata.get('page_number', 'N/A'),
                        'content': node.node.text[:500] + '...',  # Preview
                        'score': node.score,
                        'filepath': metadata.get('filepath'),
                        'chunk_index': metadata.get('chunk_index'),
                        'has_tables': metadata.get('has_tables', False),
                        'has_headings': metadata.get('has_headings', False),
                        'section_heading': metadata.get('section_heading', '')
                    })

            # Format answer with citations
            formatted_answer = self._format_answer_with_citations(answer, sources)

            print(f"\n{'='*70}\n")

            return formatted_answer, sources

        except Exception as e:
            print(f"✗ Error during query: {e}")
            return f"Error processing query: {str(e)}", []

    def _should_use_sub_questions(self, question: str) -> bool:
        """
        Determine if question requires sub-question decomposition
        """
        # Keywords indicating complex queries
        complex_keywords = [
            'compare', 'difference', 'versus', 'vs',
            'relationship', 'how does', 'why does',
            'both', 'multiple', 'all', 'each',
            'analyze', 'evaluate', 'assess'
        ]

        question_lower = question.lower()
        return any(keyword in question_lower for keyword in complex_keywords)

    def _format_answer_with_citations(self, answer: str, sources: List[Dict]) -> str:
        """
        Add citations to answer
        """
        if not sources:
            return answer

        # Add citation section
        citations = "\n\n**Sources:**\n"
        for i, source in enumerate(sources, 1):
            filename = source.get('filename', 'Unknown')
            page = source.get('page_number', 'N/A')
            section = source.get('section_heading', '')

            citation = f"{i}. [{filename}, Page {page}"
            if section:
                citation += f", Section: {section}"
            citation += "]"

            citations += f"\n{citation}"

        return answer + citations

    def search_documents(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search with LlamaIndex retriever
        """
        print(f"\n🔍 Searching documents...")

        try:
            retriever = self.index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)

            results = []
            for node in nodes:
                metadata = node.node.metadata
                results.append({
                    'chunk_id': metadata.get('chunk_index'),
                    'document_id': metadata.get('document_id'),
                    'filename': metadata.get('filename'),
                    'content': node.node.text,
                    'page_number': metadata.get('page_number'),
                    'similarity_score': node.score,
                    'filepath': metadata.get('filepath'),
                    'section_heading': metadata.get('section_heading', ''),
                    'has_tables': metadata.get('has_tables', False)
                })

            print(f"✓ Found {len(results)} results\n")
            return results

        except Exception as e:
            print(f"✗ Error during search: {e}")
            return []

    def list_documents(self) -> List[Document]:
        """List all documents in the system"""
        return self.db.get_all_documents()

    def get_document_info(self, doc_id: int) -> Optional[Document]:
        """Get information about a specific document"""
        return self.db.get_document_by_id(doc_id)

    def delete_document(self, doc_id: int) -> bool:
        """Delete a document and all its chunks"""
        try:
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

                    # Note: Qdrant doesn't support easy deletion by document_id
                    # In production, you'd rebuild the index or implement custom deletion

                    print(f"✓ Document {doc_id} deleted successfully")
                    return True
            finally:
                session.close()

        except Exception as e:
            print(f"✗ Error deleting document: {e}")
            return False

        return False
