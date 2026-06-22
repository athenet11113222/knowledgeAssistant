from langchain_core.tools import tool
from retriever.hybrid_search import HybridSearcher

_searcher: HybridSearcher | None = None


def set_searcher(searcher: HybridSearcher):
    global _searcher
    _searcher = searcher


def get_searcher() -> HybridSearcher | None:
    return _searcher


@tool
def search_knowledge(query: str) -> str:
    """在个人知识库中搜索相关文档。当需要查找已保存的知识、回顾信息或回答用户关于知识库内容的问题时使用此工具。

    Args:
        query: 搜索查询字符串，描述要查找的知识主题
    """
    if _searcher is None:
        return "知识库检索器尚未初始化，请稍后重试。"
    results = _searcher.search(query)
    if not results:
        return "未在知识库中找到相关内容。"
    lines = []
    for i, doc in enumerate(results, 1):
        lines.append(f"{i}. [{doc['title']}] (id: {doc['id']}, 相关度: {doc['score']})")
        lines.append(f"   {doc['content'][:300]}")
        if len(doc["content"]) > 300:
            lines.append("   ...")
        lines.append("")
    return "\n".join(lines)
