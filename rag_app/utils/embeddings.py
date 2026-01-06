"""
Embedding generation and similarity search utilities
"""
import os
from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import ollama


class EmbeddingGenerator:
    """Generate embeddings using Ollama"""

    def __init__(self, host: str = None, model: str = None):
        self.host = host or os.getenv('OLLAMA_HOST', 'localhost:11434')
        # Use dedicated embedding model if specified, otherwise fall back to main model
        self.model = model or os.getenv('OLLAMA_EMBEDDING_MODEL') or os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')

        # Configure ollama client
        self.client = ollama.Client(host=f"http://{self.host}")

        print(f"Embedding model: {self.model}")

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a given text using Ollama
        """
        try:
            response = self.client.embeddings(
                model=self.model,
                prompt=text
            )
            return response['embedding']
        except Exception as e:
            print(f"Error generating embedding: {e}")
            # Return zero vector as fallback
            return [0.0] * 384  # Common embedding size

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts
        """
        embeddings = []
        for text in texts:
            embedding = self.generate_embedding(text)
            embeddings.append(embedding)
        return embeddings


class VectorSearch:
    """Perform similarity search on embeddings"""

    @staticmethod
    def cosine_similarity_search(
            query_embedding: List[float],
            document_embeddings: List[Tuple[int, List[float]]],
            top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Find top-k most similar documents using cosine similarity

        Args:
            query_embedding: Query embedding vector
            document_embeddings: List of (chunk_id, embedding) tuples
            top_k: Number of top results to return

        Returns:
            List of (chunk_id, similarity_score) tuples, sorted by score descending
        """
        if not document_embeddings:
            return []

        # Convert to numpy arrays
        query_vec = np.array(query_embedding).reshape(1, -1)

        # Extract embeddings and IDs
        chunk_ids = [item[0] for item in document_embeddings]
        embeddings_matrix = np.array([item[1] for item in document_embeddings])

        # Calculate cosine similarity
        similarities = cosine_similarity(query_vec, embeddings_matrix)[0]

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # Return chunk IDs with scores
        results = [(chunk_ids[idx], float(similarities[idx])) for idx in top_indices]

        return results

    @staticmethod
    def parse_embedding_string(embedding_str: str) -> List[float]:
        """
        Parse comma-separated embedding string to list of floats
        """
        try:
            return [float(x) for x in embedding_str.split(',')]
        except Exception as e:
            print(f"Error parsing embedding: {e}")
            return []
