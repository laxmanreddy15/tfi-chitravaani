# rag/rag_pipeline.py

import json
import os
import hashlib
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline


# --------------------------------------------------
# Paths
# --------------------------------------------------
_MOVIES_PATH = os.path.join("data", "movies.json")
_CACHE_PATH = os.path.join("data", "embeddings_cache.pkl")
_SIMILARITY_THRESHOLD = 0.3


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def _file_hash(path: str) -> str:
    """SHA-256 hash of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_cache():
    """Return (hash, texts, metadata, embeddings) or None if cache is stale/missing."""
    if not os.path.exists(_CACHE_PATH):
        return None
    try:
        with open(_CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
        current_hash = _file_hash(_MOVIES_PATH)
        if cache.get("data_hash") == current_hash:
            return cache
    except Exception:
        pass
    return None


def _save_cache(data_hash, texts, metadata, embeddings):
    """Persist embeddings cache to disk."""
    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    with open(_CACHE_PATH, "wb") as f:
        pickle.dump(
            {"data_hash": data_hash, "texts": texts, "metadata": metadata, "embeddings": embeddings},
            f,
        )


# --------------------------------------------------
# 1  Load movie dataset & build / load embeddings
# --------------------------------------------------
with open(_MOVIES_PATH, "r", encoding="utf-8") as f:
    movies = json.load(f)

texts = []
metadata = []
for movie in movies:
    content = "\n".join([f"{k}: {v}" for k, v in movie.items()])
    texts.append(content)
    metadata.append(movie.get("movie_name", "Unknown"))

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

cache = _load_cache()
if cache is not None:
    embeddings = cache["embeddings"]
else:
    embeddings = embedding_model.encode(texts, convert_to_tensor=True)
    _save_cache(_file_hash(_MOVIES_PATH), texts, metadata, embeddings)


# --------------------------------------------------
# 2  Load lightweight LLM (offline-friendly)
# --------------------------------------------------
generator = pipeline(
    "text2text-generation", model="google/flan-t5-small", max_new_tokens=256
)


# --------------------------------------------------
# 3  QA Function (NO hallucination)
# --------------------------------------------------
def qa_chain(question: str):
    question_embedding = embedding_model.encode(question, convert_to_tensor=True)

    scores = util.cos_sim(question_embedding, embeddings)[0]

    # Apply threshold before selecting top-k
    scores_np = scores.cpu().numpy()
    above_threshold = np.where(scores_np >= _SIMILARITY_THRESHOLD)[0]

    if len(above_threshold) == 0:
        return {
            "result": "The requested information is not available in the provided dataset.",
            "source_documents": [],
        }

    # Among those above threshold, pick top-3 (or fewer)
    k = min(3, len(above_threshold))
    top_indices = above_threshold[np.argsort(scores_np[above_threshold])[-k:][::-1]]
    top_k = top_indices.tolist()

    context = "\n\n".join(texts[i] for i in top_k)

    prompt = f"""
You are a Tollywood Movie Knowledge Assistant.

Answer ONLY using the context below.
Do NOT guess.
Do NOT use external knowledge.

If the answer is not present, reply exactly:
"The requested information is not available in the provided dataset."

Context:
{context}

Question:
{question}

Answer:
"""

    response = generator(prompt)[0]["generated_text"]

    return {
        "result": response,
        "source_documents": [{"movie_name": metadata[i]} for i in top_k],
    }
