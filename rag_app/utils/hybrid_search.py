"""
Hybrid Search Implementation: Combines Dense (Vector) and Sparse (BM25) Retrieval
Uses Reciprocal Rank Fusion (RRF) to combine results
"""
import os
from typing import List, Tuple, Dict, Optional
import numpy as np
from rank_bm25 import BM25Okapi


class BM25Search:
    """BM25 keyword-based search for exact matching"""

    def __init__(self):
        self.bm25 = None
        self.corpus_ids = []
        self.tokenized_corpus = []

    def index_documents(self, documents: List[Tuple[int, str]]):
        """
        Index documents for BM25 search

        Args:
            documents: List of (chunk_id, content) tuples
        """
        if not documents:
            print("Warning: No documents to index for BM25")
            return

        self.corpus_ids = [doc_id for doc_id, _ in documents]
        corpus_texts = [content for _, content in documents]

        # Tokenize corpus (simple whitespace tokenization)
        self.tokenized_corpus = [self._tokenize(text) for text in corpus_texts]

        # Create BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print(f"BM25 index created with {len(self.corpus_ids)} documents")

    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization: lowercase and split on whitespace
        Can be enhanced with stemming/lemmatization
        """
        return text.lower().split()

    def search(self, query: str, top_k: int = 50) -> List[Tuple[int, float]]:
        """
        Search using BM25

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of (chunk_id, score) tuples sorted by relevance
        """
        if self.bm25 is None:
            print("Warning: BM25 index not initialized")
            return []

        # Tokenize query
        tokenized_query = self._tokenize(query)

        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Return chunk IDs with scores
        results = [
            (self.corpus_ids[idx], float(scores[idx]))
            for idx in top_indices
            if scores[idx] > 0  # Only return non-zero scores
        ]

        return results


class ReciprocalRankFusion:
    """
    Reciprocal Rank Fusion (RRF) for combining multiple ranked lists
    Paper: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
    """

    @staticmethod
    def fuse(
        vector_results: List[Tuple[int, float]],
        bm25_results: List[Tuple[int, float]],
        k: int = 60,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5
    ) -> List[Tuple[int, float]]:
        """
        Fuse results from vector and BM25 search using RRF

        Args:
            vector_results: List of (chunk_id, score) from vector search
            bm25_results: List of (chunk_id, score) from BM25 search
            k: RRF constant (typically 60)
            vector_weight: Weight for vector search results
            bm25_weight: Weight for BM25 search results

        Returns:
            Fused list of (chunk_id, combined_score) sorted by score
        """
        # Create dictionaries for easier lookup
        rrf_scores = {}

        # Process vector results
        for rank, (chunk_id, score) in enumerate(vector_results, start=1):
            rrf_score = vector_weight / (k + rank)
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + rrf_score

        # Process BM25 results
        for rank, (chunk_id, score) in enumerate(bm25_results, start=1):
            rrf_score = bm25_weight / (k + rank)
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + rrf_score

        # Sort by combined score
        fused_results = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return fused_results


class HybridSearch:
    """
    Combines Dense (Vector) and Sparse (BM25) search
    """

    def __init__(self):
        self.bm25_search = BM25Search()
        self.use_hybrid = os.getenv('USE_HYBRID_SEARCH', 'true').lower() == 'true'

        print(f"Hybrid Search: {'Enabled' if self.use_hybrid else 'Disabled (Vector-only)'}")

    def index_documents(self, documents: List[Tuple[int, str]]):
        """
        Index documents for BM25 search

        Args:
            documents: List of (chunk_id, content) tuples
        """
        if self.use_hybrid:
            self.bm25_search.index_documents(documents)

    def search(
        self,
        query: str,
        vector_search_func,
        query_embedding: List[float],
        document_embeddings: List[Tuple[int, List[float]]],
        top_k: int = 50
    ) -> List[Tuple[int, float]]:
        """
        Perform hybrid search combining vector and BM25 results

        Args:
            query: Search query string
            vector_search_func: Function to perform vector search
            query_embedding: Query embedding vector
            document_embeddings: List of (chunk_id, embedding) tuples
            top_k: Number of results to retrieve before reranking

        Returns:
            List of (chunk_id, score) tuples sorted by relevance
        """
        # Perform vector search
        vector_results = vector_search_func(
            query_embedding,
            document_embeddings,
            top_k
        )

        if not self.use_hybrid:
            # Return only vector search results
            return vector_results

        # Perform BM25 search
        bm25_results = self.bm25_search.search(query, top_k)

        if not bm25_results:
            # Fallback to vector search if BM25 fails
            print("BM25 search returned no results, using vector search only")
            return vector_results

        # Fuse results using Reciprocal Rank Fusion
        fused_results = ReciprocalRankFusion.fuse(
            vector_results,
            bm25_results,
            k=60,
            vector_weight=0.6,  # Slightly favor vector search
            bm25_weight=0.4
        )

        # Return top-k fused results
        return fused_results[:top_k]
