import os
import uuid
import frontmatter
from datetime import datetime, timezone

from config import KNOWLEDGE_BASE_DIR

os.makedirs(KNOWLEDGE_BASE_DIR, exist_ok=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_document(title: str, content: str, tags: list[str] | None = None,
                    source: str = "manual") -> str:
    doc_id = uuid.uuid4().hex[:12]
    now = _now_iso()
    post = frontmatter.Post(
        content,
        id=doc_id,
        title=title,
        created_at=now,
        updated_at=now,
        tags=tags or [],
        source=source,
    )
    filepath = os.path.join(KNOWLEDGE_BASE_DIR, f"{title+doc_id}.md")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(frontmatter.dumps(post))
    return filepath


def read_document(doc_id: str) -> dict | None:
    filepath = _find_file(doc_id)
    if not filepath:
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        post = frontmatter.load(f)
    return {
        "id": post.get("id", ""),
        "title": post.get("title", ""),
        "content": post.content,
        "tags": post.get("tags", []),
        "created_at": post.get("created_at", ""),
        "updated_at": post.get("updated_at", ""),
        "source": post.get("source", ""),
        "filepath": filepath,
    }


def update_document(doc_id: str, content: str | None = None,
                    title: str | None = None, tags: list[str] | None = None) -> str | None:
    filepath = _find_file(doc_id)
    if not filepath:
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        post = frontmatter.load(f)
    if content is not None:
        post.content = content
    if title is not None:
        post["title"] = title
    if tags is not None:
        post["tags"] = tags
    post["updated_at"] = _now_iso()
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(frontmatter.dumps(post))
    return filepath


def delete_document(doc_id: str) -> bool:
    filepath = _find_file(doc_id)
    if not filepath:
        return False
    os.remove(filepath)
    return True


def list_documents() -> list[dict]:
    docs = []
    for fname in os.listdir(KNOWLEDGE_BASE_DIR):
        if not fname.endswith(".md"):
            continue
        filepath = os.path.join(KNOWLEDGE_BASE_DIR, fname)
        with open(filepath, "r", encoding="utf-8") as f:
            post = frontmatter.load(f)
        docs.append({
            "id": post.get("id", ""),
            "title": post.get("title", ""),
            "content": post.content,
            "tags": post.get("tags", []),
            "created_at": post.get("created_at", ""),
            "updated_at": post.get("updated_at", ""),
            "source": post.get("source", ""),
            "filepath": filepath,
        })
    return docs


def get_all_filepaths() -> list[str]:
    return [
        os.path.join(KNOWLEDGE_BASE_DIR, f)
        for f in os.listdir(KNOWLEDGE_BASE_DIR)
        if f.endswith(".md")
    ]


def _find_file(doc_id: str) -> str | None:
    filepath = os.path.join(KNOWLEDGE_BASE_DIR, f"{doc_id}.md")
    if os.path.exists(filepath):
        return filepath
    for fname in os.listdir(KNOWLEDGE_BASE_DIR):
        if fname == f"{doc_id}.md":
            return os.path.join(KNOWLEDGE_BASE_DIR, fname)
    return None
