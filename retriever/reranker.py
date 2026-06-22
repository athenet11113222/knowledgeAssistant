"""
DeepSeek-based reranker for improving retrieval precision.

After hybrid search retrieves a pool of candidate documents, the reranker
uses DeepSeek API to score each (query, document) pair on a 1-10 relevance
scale, then re-sorts the candidates by that score.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_deepseek import ChatDeepSeek

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, MODEL_NAME

RERANK_SYSTEM_PROMPT = """你是一个专业的文档相关性评估助手。你的任务是根据用户查询，给文档的相关性打分。

评分标准：
- 10 分：文档内容直接、完整地回答了查询问题
- 8-9 分：文档内容高度相关，涵盖了查询的大部分要点
- 6-7 分：文档内容部分相关，涉及查询的某些方面
- 4-5 分：文档内容关联较弱，仅略微提及查询主题
- 1-3 分：文档内容与查询基本无关
- 0 分：文档内容与查询完全无关

请**只返回一个数字（0-10）**，不要返回任何其他文字、解释或标点符号。"""


def _parse_score(text: str) -> float:
    """Extract a numeric score (0-10) from the model response.

    Tries to find an integer or a float like 7.5, falling back to 0 on failure.
    """
    if not text:
        return 0.0
    # Try to match a standalone number (possibly with one decimal)
    match = re.search(r"\b(\d+(?:\.\d)?)\b", text.strip())
    if match:
        score = float(match.group(1))
        return max(0.0, min(10.0, score))
    return 0.0


class DeepSeekReranker:
    """Re-rank documents using DeepSeek API pointwise relevance scoring."""

    def __init__(self, max_workers: int = 5):
        self._llm = ChatDeepSeek(
            model=MODEL_NAME,
            api_key=DEEPSEEK_API_KEY,
            api_base=DEEPSEEK_BASE_URL,
            temperature=0.0,
            extra_body={"thinking": {"type": "disabled"}},
        )
        self._max_workers = max_workers

    def _score_single(self, query: str, doc: dict) -> float:
        """Ask DeepSeek to score one document against the query."""
        # Truncate very long documents to avoid excessive token usage
        content = doc.get("content", "")
        if len(content) > 1500:
            content = content[:1500] + "..."

        user_prompt = f"查询：{query}\n\n文档标题：{doc.get('title', '')}\n\n文档内容：{content}"

        try:
            response = self._llm.invoke(
                [
                    {"role": "system", "content": RERANK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
            )
            score = _parse_score(response.content if hasattr(response, "content") else str(response))
            return score
        except Exception:
            return 0.0

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """Re-rank candidate documents by DeepSeek relevance scores.

        Args:
            query: The user's search query.
            candidates: Candidate documents from the initial retrieval stage.
                        Each dict should have at least 'id', 'title', 'content'.

        Returns:
            Documents re-sorted by DeepSeek score (descending), each with an
            added ``rerank_score`` field.
        """
        if not candidates:
            return []

        # Score every candidate in parallel
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            future_to_doc = {
                executor.submit(self._score_single, query, doc): doc
                for doc in candidates
            }
            for future in as_completed(future_to_doc):
                doc = future_to_doc[future]
                try:
                    doc["rerank_score"] = future.result()
                except Exception:
                    doc["rerank_score"] = 0.0

        # Sort by rerank score descending
        candidates.sort(key=lambda d: d.get("rerank_score", 0), reverse=True)
        return candidates
