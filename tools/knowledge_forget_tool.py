from langchain_core.tools import tool
from knowledge_manager import list_documents


@tool
def find_outdated_knowledge(topic: str) -> str:
    """在知识库中查找与指定主题相关的可能过时知识文档。仅做查找和呈现，不执行删除。
当用户要求"遗忘知识"、"清理过时内容"、"删除关于X的文档"时调用。

    Args:
        topic: 要查找过时知识的主题关键词
    """
    all_docs = list_documents()
    if not all_docs:
        return "知识库中没有任何文档。"

    # 简单的关键词匹配查找相关文档
    topic_lower = topic.lower()
    matched = []
    for doc in all_docs:
        title = doc.get("title", "").lower()
        content = doc.get("content", "").lower()
        tags = " ".join(doc.get("tags", [])).lower()
        combined = f"{title} {content[:500]} {tags}"
        if topic_lower in combined:
            matched.append(doc)

    if not matched:
        return f"知识库中未找到与「{topic}」相关的文档。"

    lines = [f"找到 {len(matched)} 个可能与「{topic}」相关的文档：\n"]
    for i, doc in enumerate(matched, 1):
        content_preview = doc["content"][:200].replace("\n", " ")
        lines.append(f"{i}. **{doc['title']}**")
        lines.append(f"   - ID: `{doc['id']}`")
        lines.append(f"   - 标签: {', '.join(doc.get('tags', []))}")
        lines.append(f"   - 更新时间: {doc.get('updated_at', '未知')}")
        lines.append(f"   - 内容预览: {content_preview}...")
        lines.append("")
    lines.append("请用户检查以上文档，确认后手动告知需要删除哪个文档的ID。")
    return "\n".join(lines)
