"""
DeepSeek-based query rewriter for improving retrieval recall.

Before hybrid search, the rewriter uses DeepSeek API to generate multiple
search-optimized query variants from the user's original question.  Searching
with these variants and merging the results improves recall, especially for
vague or under-specified queries.
"""

from __future__ import annotations

from langchain_deepseek import ChatDeepSeek

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, MODEL_NAME

REWRITE_SYSTEM_PROMPT = """你是一个查询改写助手。你的任务是把用户的原始问题改写成 3 个更适合检索的查询语句。

改写策略：
1. **精确化**：提取核心实体和关键短语，形成关键词式查询
2. **扩展化**：补充相关的同义词、上位词或相关概念，扩大检索范围
3. **角度切换**：从不同角度描述同一信息需求

输出格式：每行一个查询，共 3 行，不要编号、不要前缀、不要任何其他内容。

示例：
用户问题：Python 怎么处理文件？
Python 文件操作 读写 open 方法
如何用 Python 读取和写入文本文件
Python 文件IO 上下文管理器 with语句"""


class QueryRewriter:
    """Rewrite a user query into multiple retrieval-optimized variants using DeepSeek."""

    def __init__(self):
        self._llm = ChatDeepSeek(
            model=MODEL_NAME,
            api_key=DEEPSEEK_API_KEY,
            api_base=DEEPSEEK_BASE_URL,
            temperature=0.3,  # Slight creativity for diverse variants
            extra_body={"thinking": {"type": "disabled"}},
        )

    def rewrite(self, query: str) -> list[str]:
        """Generate search-optimized query variants.

        Args:
            query: The user's original question.

        Returns:
            A list of queries to search with — the original query followed by
            rewritten variants.  Empty lines are filtered out.
        """
        try:
            response = self._llm.invoke(
                [
                    {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ]
            )
            text = response.content if hasattr(response, "content") else str(response)
        except Exception:
            return [query]  # Fallback: just use the original query

        # Parse: one query per line, skip empty / whitespace-only lines
        variants = [line.strip() for line in text.strip().split("\n") if line.strip()]

        # Keep at most 3 variants; prepend the original query
        return [query] + variants[:3]
