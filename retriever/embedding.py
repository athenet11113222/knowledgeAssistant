import os

from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

from config import EMBEDDING_MODEL, EMBEDDING_MODEL_PATH

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        if EMBEDDING_MODEL_PATH and os.path.isdir(EMBEDDING_MODEL_PATH):
            _model = SentenceTransformer(EMBEDDING_MODEL_PATH)
        else:
            _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def encode(texts: list[str]) -> np.ndarray:
    model = get_model()
    return model.encode(texts, normalize_embeddings=True)


def build_faiss_index(documents: list[dict]) -> faiss.IndexFlatIP:
    texts = [f"{doc['title']}\n{doc['content']}" for doc in documents]
    embeddings = encode(texts)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    return index
