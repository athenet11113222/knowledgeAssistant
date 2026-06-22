from langchain_core.tools import tool
from knowledge_manager import create_document


@tool
def save_conversation_to_knowledge(title: str, conversation_summary: str, tags: list[str] | None = None) -> str:
    """将当前对话内容整理并保存到知识库。当用户表达"保存对话"、"记录这段讨论"、"整理到知识库"等意图时调用。

    Args:
        title: 知识文档的标题
        conversation_summary: 对话内容的完整整理，使用Markdown格式，包含关键信息、讨论要点和结论
        tags: 可选标签列表，如 ["python", "langchain"]
    """
    if not title or not conversation_summary:
        return "错误：标题和对话内容不能为空。"
    filepath = create_document(
        title=title,
        content=conversation_summary,
        tags=tags or [],
        source="conversation",
    )
    from agent import refresh_searcher
    from tools.rag_tool import get_searcher
    refresh_searcher(get_searcher())
    return f"对话已保存为知识文档：{filepath}\n标题：{title}\n标签：{', '.join(tags or [])}"
