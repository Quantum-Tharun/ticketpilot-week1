import hashlib
import json
import math
import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")

embed_client = genai.Client(api_key=API_KEY)
EMBED_MODELS = ["gemini-embedding-001", "text-embedding-004"]
POLICY_DIR = "policies"
CACHE_FILE = "embeddings_cache.json"

_INDEX_READY = False
_INDEXED_CHUNKS = []
_FORCED_TOP_K = None


def set_forced_top_k(k):
    """Optional override used by the top_k=1 vs top_k=3 sensitivity test."""
    global _FORCED_TOP_K
    _FORCED_TOP_K = k


def chunk_text(text: str, max_words: int = 120, overlap_words: int = 20) -> list[str]:
    """Split a policy document into focused overlapping chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_words = []

    for para in paragraphs:
        para_words = para.split()
        if current_words and len(current_words) + len(para_words) > max_words:
            chunks.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words > 0 else []
        current_words.extend(para_words)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _embed_text(text: str, retries: int = 3) -> list[float]:
    last_error = None
    for model_id in EMBED_MODELS:
        for attempt in range(retries):
            try:
                response = embed_client.models.embed_content(
                    model=model_id,
                    contents=text,
                )
                return list(response.embeddings[0].values)
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "404" in err_str:
                    break
                if "429" in err_str or "503" in err_str:
                    time.sleep(2 * (attempt + 1))
                else:
                    raise
    raise last_error


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_or_build_index(verbose: bool = True) -> dict:
    """Chunk policy .txt files, reuse cached vectors by SHA-256 hash, and embed only new chunks."""
    global _INDEX_READY, _INDEXED_CHUNKS

    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)

    if not os.path.isdir(POLICY_DIR):
        raise FileNotFoundError(f"Policy directory '{POLICY_DIR}' not found.")

    indexed = []
    cache_hits = 0
    newly_embedded = 0

    for filename in sorted(os.listdir(POLICY_DIR)):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(POLICY_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            raw_text = f.read()

        chunks = chunk_text(raw_text)
        for idx, chunk in enumerate(chunks, start=1):
            chunk_hash = _hash_text(chunk)
            chunk_id = f"{filename}#chunk-{idx}"

            if chunk_hash in cache:
                vector = cache[chunk_hash]["embedding"]
                cache_hits += 1
            else:
                vector = _embed_text(chunk)
                cache[chunk_hash] = {
                    "chunk_id": chunk_id,
                    "source": filename,
                    "text": chunk,
                    "embedding": vector,
                }
                newly_embedded += 1

            indexed.append(
                {
                    "chunk_id": chunk_id,
                    "source": filename,
                    "text": chunk,
                    "embedding": vector,
                }
            )

    if newly_embedded > 0 or not os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)

    _INDEXED_CHUNKS = indexed
    _INDEX_READY = True

    stats = {
        "total_chunks": len(indexed),
        "cache_hits": cache_hits,
        "newly_embedded": newly_embedded,
    }
    if verbose:
        print(
            f"[RAG INDEX] Ready: {stats['total_chunks']} chunks | "
            f"Cache hits: {stats['cache_hits']} | Newly embedded: {stats['newly_embedded']}"
        )
    return stats


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Search TicketPilot's internal policy documents using cosine similarity and return top_k chunks."""
    if not _INDEX_READY:
        load_or_build_index(verbose=False)

    effective_k = _FORCED_TOP_K if _FORCED_TOP_K is not None else max(1, min(int(top_k), 5))
    query_vec = _embed_text(query)

    scored = []
    for item in _INDEXED_CHUNKS:
        score = cosine_similarity(query_vec, item["embedding"])
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_results = [
        {
            "chunk_id": item["chunk_id"],
            "source": item["source"],
            "similarity": round(score, 4),
            "text": item["text"],
        }
        for score, item in scored[:effective_k]
    ]

    return {
        "query": query,
        "top_k": effective_k,
        "matches": top_results,
    }