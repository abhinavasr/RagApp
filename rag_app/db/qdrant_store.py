"""
Qdrant Vector Database for Persistent Vector Storage
Replaces in-memory FAISS with a scalable, persistent solution
"""
import os
from typing import List, Tuple, Optional, Dict
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SearchRequest
)


class QdrantVectorStore:
    """
    Qdrant vector database for persistent vector storage
    Supports collections (namespaces) for multi-store architecture
    """

    def __init__(
        self,
        host: str = None,
        port: int = None,
        collection_name: str = None
    ):
        self.host = host or os.getenv('QDRANT_HOST', 'localhost')
        self.port = int(port or os.getenv('QDRANT_PORT', 6333))
        self.collection_name = collection_name or os.getenv(
            'QDRANT_COLLECTION_NAME',
            'rag_documents'
        )

        # Initialize client
        self.client = None
        self.embedding_dim = None

    def connect(self) -> bool:
        """Connect to Qdrant server"""
        try:
            self.client = QdrantClient(host=self.host, port=self.port)

            # Test connection
            collections = self.client.get_collections()
            print(f"✓ Connected to Qdrant at {self.host}:{self.port}")
            return True

        except Exception as e:
            print(f"✗ Failed to connect to Qdrant: {e}")
            return False

    def create_collection(self, embedding_dim: int, recreate: bool = False):
        """
        Create or recreate collection

        Args:
            embedding_dim: Dimension of embedding vectors
            recreate: If True, delete existing collection and create new one
        """
        try:
            self.embedding_dim = embedding_dim

            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_exists = any(
                c.name == self.collection_name for c in collections
            )

            if collection_exists:
                if recreate:
                    print(f"Deleting existing collection: {self.collection_name}")
                    self.client.delete_collection(self.collection_name)
                else:
                    print(f"Collection already exists: {self.collection_name}")
                    return

            # Create collection
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=embedding_dim,
                    distance=Distance.COSINE
                )
            )

            print(f"✓ Created collection: {self.collection_name}")

        except Exception as e:
            print(f"✗ Error creating collection: {e}")
            raise

    def add_chunks(
        self,
        chunk_ids: List[int],
        embeddings: List[List[float]],
        contents: List[str],
        document_ids: List[int],
        filenames: List[str],
        page_numbers: List[Optional[int]],
        metadata_list: List[Dict] = None
    ):
        """
        Add document chunks to Qdrant

        Args:
            chunk_ids: List of chunk IDs
            embeddings: List of embedding vectors
            contents: List of chunk contents
            document_ids: List of document IDs
            filenames: List of filenames
            page_numbers: List of page numbers (can be None)
            metadata_list: Optional list of metadata dicts
        """
        if not embeddings:
            return

        # Ensure collection exists
        if self.embedding_dim is None:
            self.embedding_dim = len(embeddings[0])
            self.create_collection(self.embedding_dim)

        # Prepare points
        points = []

        for i, (chunk_id, embedding, content, doc_id, filename, page_num) in enumerate(
            zip(chunk_ids, embeddings, contents, document_ids, filenames, page_numbers)
        ):
            # Get metadata if provided
            metadata = metadata_list[i] if metadata_list else {}

            # Create payload
            payload = {
                'chunk_id': chunk_id,
                'document_id': doc_id,
                'filename': filename,
                'content': content,
                'page_number': page_num,
                **metadata  # Include any additional metadata
            }

            # Create point
            point = PointStruct(
                id=chunk_id,
                vector=embedding,
                payload=payload
            )

            points.append(point)

        # Upload points in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )

        print(f"✓ Added {len(points)} chunks to Qdrant")

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 50,
        document_id: Optional[int] = None
    ) -> List[Tuple[int, float, Dict]]:
        """
        Search for similar vectors

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            document_id: Optional filter by document ID

        Returns:
            List of (chunk_id, score, payload) tuples
        """
        try:
            # Build filter if document_id is specified
            query_filter = None
            if document_id is not None:
                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key='document_id',
                            match=MatchValue(value=document_id)
                        )
                    ]
                )

            # Perform search
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                query_filter=query_filter
            )

            # Format results
            search_results = [
                (result.id, result.score, result.payload)
                for result in results
            ]

            return search_results

        except Exception as e:
            print(f"Error during Qdrant search: {e}")
            return []

    def get_all_chunks(self) -> List[Dict]:
        """
        Get all chunks from the collection

        Returns:
            List of chunk payloads
        """
        try:
            # Scroll through all points
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000  # Adjust based on your needs
            )

            chunks = [
                {
                    'id': point.id,
                    **point.payload
                }
                for point in points
            ]

            return chunks

        except Exception as e:
            print(f"Error getting chunks: {e}")
            return []

    def delete_document(self, document_id: int):
        """
        Delete all chunks for a document

        Args:
            document_id: Document ID to delete
        """
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key='document_id',
                            match=MatchValue(value=document_id)
                        )
                    ]
                )
            )

            print(f"✓ Deleted chunks for document {document_id}")

        except Exception as e:
            print(f"Error deleting document: {e}")

    def get_collection_info(self) -> Dict:
        """Get information about the collection"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                'name': info.config.params.vectors.size,
                'vectors_count': info.vectors_count,
                'points_count': info.points_count
            }
        except Exception as e:
            print(f"Error getting collection info: {e}")
            return {}
