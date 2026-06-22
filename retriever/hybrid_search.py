import numpy as np
import faiss

from config import (
    SEMANTIC_WEIGHT, KEYWORD_WEIGHT, TOP_K,
    QUERY_REWRITE_ENABLED,
    RERANK_ENABLED, RERANK_CANDIDATE_COUNT, RERANK_TOP_K,
)
from retriever.embedding import encode, build_faiss_index
from retriever.keyword_search import KeywordSearch
from retriever.reranker import DeepSeekReranker
from retriever.query_rewriter import QueryRewriter


class HybridSearcher:
    def __init__(self, documents: list[dict]):
        self.documents = documents
        self.index: faiss.IndexFlatIP | None = None
        self.keyword_searcher = KeywordSearch(documents)
        self._rewriter: QueryRewriter | None = None
        self._reranker: DeepSeekReranker | None = None
        if QUERY_REWRITE_ENABLED:
            self._rewriter = QueryRewriter()
        if RERANK_ENABLED:
            self._reranker = DeepSeekReranker()
        if documents:
            self.index = build_faiss_index(documents)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _hybrid_score(self, query: str) -> dict[int, float]:
        """Run semantic + keyword search and return {doc_index: combined_score}."""
        results: dict[int, float] = {}

        # Semantic search
        if self.index:
            query_vec = encode([query]).astype(np.float32)
            distances, indices = self.index.search(query_vec, len(self.documents))
            for j in range(len(self.documents)):
                idx = int(indices[0][j])
                score = float(distances[0][j])
                results[idx] = SEMANTIC_WEIGHT * score

        # Keyword search
        kw_results = self.keyword_searcher.search(query, top_k=len(self.documents))
        for idx, score in kw_results:
            results[idx] = results.get(idx, 0) + KEYWORD_WEIGHT * score

        return results

    @staticmethod
    def _merge_multi_query(all_results: list[dict[int, float]]) -> dict[int, float]:
        """Merge results from multiple queries by taking the maximum score per doc."""
        merged: dict[int, float] = {}
        for results in all_results:
            for idx, score in results.items():
                if idx not in merged or score > merged[idx]:
                    merged[idx] = score
        return merged

    def _build_output(self, ranked: list[tuple[int, float]]) -> list[dict]:
        """Convert ranked (idx, score) pairs into the standard output format."""
        output = []
        for idx, score in ranked:
            doc = self.documents[idx]
            output.append({
                "id": doc["id"],
                "title": doc["title"],
                "content": doc["content"][:500],
                "tags": doc["tags"],
                "score": round(score, 4),
            })
        return output

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        if not self.documents:
            return []

        # --- Query rewriting (optional) ---
        if self._rewriter is not None:
            queries = self._rewriter.rewrite(query)
            all_results = [self._hybrid_score(q) for q in queries]
            results = self._merge_multi_query(all_results)
        else:
            results = self._hybrid_score(query)

        # --- Reranking stage (optional) ---
        if self._reranker is not None:
            candidate_count = min(RERANK_CANDIDATE_COUNT, len(results))
            ranked_candidates = sorted(results.items(), key=lambda x: x[1], reverse=True)[:candidate_count]

            candidate_docs = []
            for idx, score in ranked_candidates:
                doc = self.documents[idx]
                candidate_docs.append({
                    "id": doc["id"],
                    "title": doc["title"],
                    "content": doc["content"][:1500],
                    "tags": doc["tags"],
                    "score": round(score, 4),
                })

            reranked = self._reranker.rerank(query, candidate_docs)
            output = reranked[:RERANK_TOP_K]
            for d in output:
                d["score"] = d.pop("rerank_score", d["score"])
            return output

        # --- Standard path (no reranking) ---
        ranked = sorted(results.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return self._build_output(ranked)

    def rebuild(self, documents: list[dict]):
        self.documents = documents
        self.keyword_searcher = KeywordSearch(documents)
        if documents:
            self.index = build_faiss_index(documents)
        else:
            self.index = None
        # Re-create rewriter & reranker to pick up config changes
        self._rewriter = QueryRewriter() if QUERY_REWRITE_ENABLED else None
        self._reranker = DeepSeekReranker() if RERANK_ENABLED else None
