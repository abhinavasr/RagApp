"""
Cross-Encoder Reranker for Two-Stage Retrieval
Uses BGE Reranker v2 for improved relevance scoring
"""
import os
from typing import List, Tuple, Dict
import torch

try:
    from sentence_transformers import CrossEncoder
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False
    print("Warning: sentence-transformers not available for reranking")


class BGEReranker:
    """
    BGE Reranker v2-m3 for cross-encoder reranking
    Significantly improves retrieval accuracy by reranking top candidates
    """

    def __init__(self, model_name: str = None):
        if not RERANKER_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required for reranking. "
                "Install with: pip install sentence-transformers"
            )

        self.model_name = model_name or os.getenv(
            'RERANKER_MODEL',
            'BAAI/bge-reranker-v2-m3'
        )

        # Check if reranking is enabled
        self.use_reranker = os.getenv('USE_RERANKER', 'true').lower() == 'true'

        if not self.use_reranker:
            print("Reranker: Disabled")
            self.model = None
            return

        print(f"Loading reranker model: {self.model_name}")

        try:
            # Load cross-encoder model
            self.model = CrossEncoder(
                self.model_name,
                max_length=512,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
            print(f"✓ Reranker loaded on {self.model.device}")
        except Exception as e:
            print(f"✗ Failed to load reranker: {e}")
            print("Falling back to no reranking")
            self.model = None
            self.use_reranker = False

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Rerank documents using cross-encoder

        Args:
            query: User query
            documents: List of document dictionaries with 'content' field
            top_k: Number of top results to return after reranking

        Returns:
            Reranked list of documents with updated scores
        """
        if not self.use_reranker or self.model is None:
            # Return original documents if reranker is disabled
            return documents[:top_k]

        if not documents:
            return []

        # Prepare pairs for cross-encoder
        pairs = [[query, doc['content']] for doc in documents]

        # Get relevance scores
        try:
            scores = self.model.predict(pairs, show_progress_bar=False)

            # Add rerank scores to documents
            for doc, score in zip(documents, scores):
                doc['rerank_score'] = float(score)

            # Sort by rerank score
            reranked_docs = sorted(
                documents,
                key=lambda x: x['rerank_score'],
                reverse=True
            )

            return reranked_docs[:top_k]

        except Exception as e:
            print(f"Error during reranking: {e}")
            # Fallback to original order
            return documents[:top_k]

    def rerank_simple(
        self,
        query: str,
        chunk_ids: List[int],
        contents: List[str],
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Rerank simple (chunk_id, content) pairs

        Args:
            query: User query
            chunk_ids: List of chunk IDs
            contents: List of content strings
            top_k: Number of results to return

        Returns:
            List of (chunk_id, rerank_score) tuples
        """
        if not self.use_reranker or self.model is None:
            # Return original order with placeholder scores
            return [(cid, 1.0) for cid in chunk_ids[:top_k]]

        if not chunk_ids:
            return []

        # Prepare pairs
        pairs = [[query, content] for content in contents]

        try:
            # Get relevance scores
            scores = self.model.predict(pairs, show_progress_bar=False)

            # Combine chunk IDs with scores
            results = list(zip(chunk_ids, scores))

            # Sort by score
            results.sort(key=lambda x: x[1], reverse=True)

            return results[:top_k]

        except Exception as e:
            print(f"Error during reranking: {e}")
            return [(cid, 1.0) for cid in chunk_ids[:top_k]]


class TwoStageRetrieval:
    """
    Implements two-stage retrieval:
    1. Stage 1: Fast retrieval using vector/hybrid search (get top 50)
    2. Stage 2: Accurate reranking using cross-encoder (get top 5)
    """

    def __init__(self):
        self.reranker = BGEReranker()

        # Get configuration
        self.top_k_retrieval = int(os.getenv('TOP_K_RETRIEVAL', 50))
        self.top_k_rerank = int(os.getenv('TOP_K_RERANK', 5))

        print(f"Two-Stage Retrieval: Retrieve {self.top_k_retrieval}, Rerank to {self.top_k_rerank}")

    def retrieve_and_rerank(
        self,
        query: str,
        initial_results: List[Dict],
    ) -> List[Dict]:
        """
        Perform two-stage retrieval with reranking

        Args:
            query: User query
            initial_results: Results from first-stage retrieval

        Returns:
            Reranked top-k results
        """
        # Take top_k from initial retrieval
        candidates = initial_results[:self.top_k_retrieval]

        if not candidates:
            return []

        print(f"  Stage 1: Retrieved {len(candidates)} candidates")

        # Rerank candidates
        reranked_results = self.reranker.rerank(
            query,
            candidates,
            top_k=self.top_k_rerank
        )

        print(f"  Stage 2: Reranked to top {len(reranked_results)} results")

        return reranked_results
