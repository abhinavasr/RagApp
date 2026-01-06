"""
Database connection and models for RAG application
"""
import os
from typing import List, Optional
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()


class Document(Base):
    """Store document metadata"""
    __tablename__ = 'documents'

    id = Column(Integer, primary_key=True)
    filename = Column(String(255), nullable=False)
    filepath = Column(String(512), nullable=False)
    file_type = Column(String(50), nullable=False)
    upload_date = Column(DateTime, default=datetime.utcnow)
    total_chunks = Column(Integer, default=0)

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Document(id={self.id}, filename='{self.filename}')>"


class DocumentChunk(Base):
    """Store document chunks with embeddings"""
    __tablename__ = 'document_chunks'

    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey('documents.id'), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=True)

    # Store embedding as text (comma-separated floats)
    embedding = Column(Text, nullable=True)

    document = relationship("Document", back_populates="chunks")

    def __repr__(self):
        return f"<DocumentChunk(id={self.id}, document_id={self.document_id}, chunk_index={self.chunk_index})>"


class DatabaseManager:
    """Manage database connections and operations"""

    def __init__(self):
        self.db_host = os.getenv('DB_HOST', 'localhost')
        self.db_port = os.getenv('DB_PORT', '5432')
        self.db_name = os.getenv('DB_NAME', 'rag_documents')
        self.db_user = os.getenv('DB_USER', 'postgres')
        self.db_password = os.getenv('DB_PASSWORD', '')

        self.connection_string = f"postgresql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
        self.engine = None
        self.Session = None

    def connect(self):
        """Establish database connection"""
        try:
            self.engine = create_engine(self.connection_string, echo=False)
            self.Session = sessionmaker(bind=self.engine)
            return True
        except Exception as e:
            print(f"Error connecting to database: {e}")
            return False

    def create_tables(self):
        """Create all tables in the database"""
        try:
            Base.metadata.create_all(self.engine)
            print("Database tables created successfully")
            return True
        except Exception as e:
            print(f"Error creating tables: {e}")
            return False

    def get_session(self):
        """Get a new database session"""
        if self.Session is None:
            self.connect()
        return self.Session()

    def add_document(self, filename: str, filepath: str, file_type: str) -> Optional[Document]:
        """Add a new document to the database"""
        session = self.get_session()
        try:
            doc = Document(filename=filename, filepath=filepath, file_type=file_type)
            session.add(doc)
            session.commit()
            session.refresh(doc)
            return doc
        except Exception as e:
            session.rollback()
            print(f"Error adding document: {e}")
            return None
        finally:
            session.close()

    def add_chunk(self, document_id: int, chunk_index: int, content: str,
                  embedding: List[float], page_number: Optional[int] = None) -> bool:
        """Add a document chunk with embedding"""
        session = self.get_session()
        try:
            # Convert embedding list to comma-separated string
            embedding_str = ','.join(map(str, embedding))

            chunk = DocumentChunk(
                document_id=document_id,
                chunk_index=chunk_index,
                content=content,
                embedding=embedding_str,
                page_number=page_number
            )
            session.add(chunk)
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            print(f"Error adding chunk: {e}")
            return False
        finally:
            session.close()

    def get_all_documents(self) -> List[Document]:
        """Retrieve all documents"""
        session = self.get_session()
        try:
            return session.query(Document).all()
        finally:
            session.close()

    def get_document_by_id(self, doc_id: int) -> Optional[Document]:
        """Retrieve a document by ID"""
        session = self.get_session()
        try:
            return session.query(Document).filter(Document.id == doc_id).first()
        finally:
            session.close()

    def get_all_chunks(self) -> List[DocumentChunk]:
        """Retrieve all document chunks"""
        session = self.get_session()
        try:
            return session.query(DocumentChunk).all()
        finally:
            session.close()

    def update_document_chunk_count(self, document_id: int, total_chunks: int):
        """Update the total chunk count for a document"""
        session = self.get_session()
        try:
            doc = session.query(Document).filter(Document.id == document_id).first()
            if doc:
                doc.total_chunks = total_chunks
                session.commit()
        except Exception as e:
            session.rollback()
            print(f"Error updating chunk count: {e}")
        finally:
            session.close()
