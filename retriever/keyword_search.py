import re
import jieba
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    text = re.sub(r"[^一-龥a-zA-Z0-9]", " ", text)
    tokens = jieba.lcut(text)
    return [t.strip().lower() for t in tokens if t.strip()]


class KeywordSearch:
    def __init__(self, documents: list[dict]):
        self.docs = documents
        self.corpus = [f"{d['title']}\n{d['content']}" for d in documents]
        self.tokenized = [_tokenize(t) for t in self.corpus]
        self.bm25 = BM25Okapi(self.tokenized) if self.tokenized else None

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if not self.bm25:
            return []
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        max_score = ranked[0][1] if ranked else 1.0
        return [(i, s / max_score) for i, s in ranked[:top_k] if max_score > 0]
