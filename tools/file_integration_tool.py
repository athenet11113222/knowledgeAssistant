import os
from langchain_core.tools import tool
from knowledge_manager import create_document


def _extract_pdf_text(filepath: str) -> str:
    import fitz
    doc = fitz.open(filepath)
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text


def _read_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


@tool
def read_local_file(file_path: str) -> str:
    """阅读本地文件内容并返回给智能体。支持PDF、TXT、MD格式。当用户提供文件路径并要求"阅读"、"查看"、"分析"文件内容时调用。

    Args:
        file_path: 要阅读的文件绝对路径，支持.pdf/.txt/.md格式
    """
    if not os.path.exists(file_path):
        return f"错误：文件不存在 - {file_path}"

    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".pdf":
            content = _extract_pdf_text(file_path)
        elif ext in (".txt", ".text", ".md"):
            content = _read_txt(file_path)
        else:
            return f"不支持的文件格式：{ext}，仅支持 PDF、TXT、MD。"
    except Exception as e:
        return f"读取文件失败：{str(e)}"

    filename = os.path.basename(file_path)
    return f"## 文件：{filename}\n\n{content}"


@tool
def save_to_knowledge_base(title: str, content: str, tags: list[str] | None = None) -> str:
    """将内容保存为知识库中的MD文档。智能体调用时应根据文档内容生成一个简洁的标题（一句话总结）。

    Args:
        title: 知识文档标题，应是一句简洁的总结，概括文档核心内容
        content: 要保存的文档正文内容，使用Markdown格式
        tags: 可选标签列表，如 ["python", "langchain"]
    """
    if not title or not content:
        return "错误：标题和内容不能为空。"

    filepath = create_document(
        title=title,
        content=content,
        tags=tags or [],
        source="agent",
    )
    from agent import refresh_searcher
    from tools.rag_tool import get_searcher
    refresh_searcher(get_searcher())
    return f"知识文档已保存：\n- 路径：{filepath}\n- 标题：{title}\n- 标签：{', '.join(tags or [])}"
