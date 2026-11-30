"""
Search Chroma for the chunks most relevant to a question, respecting permissions:
Take a question and the user's groups → embed the question
→ ask Chroma for the closest chunks that the user is allowed to see
→ return them as clean dictionaries with a score
"""

import chromadb

import config
from ingest import embed, group_key  # we reuse the same functions from indexing,
# because we need to use the same embedding models

db = chromadb.PersistentClient(path=config.DB_PATH)
col = db.get_collection(config.COLLECTION)


def permission_filter(user_groups: list[str]) -> dict:
    """Chroma filter: the chunk must carry the flag of at least one of the user's groups."""
    conditions = [{group_key(g): True} for g in user_groups]
    if len(conditions) == 1:
        return conditions[0]                      # Chroma's $or needs 2+ conditions
    return {"$or": conditions}


def retrieve(query: str, user_groups: list[str], k: int = config.TOP_K) -> list[dict]:
    if not user_groups:
        return []                                 # no identity, no access
    res = col.query(
        query_embeddings=embed([query]),
        n_results=k,
        where=permission_filter(user_groups),     # filtering happens INSIDE the search, so that restricted chunks aren't retrieved and then removed: they're never even ranked.
    )
    hits = []
    for chunk_id, text, meta, dist in zip(res["ids"][0], res["documents"][0],
                                          res["metadatas"][0], res["distances"][0]):
        score = 1 - dist                          # Chroma returns cosine DISTANCE; similarity = 1 - distance
        if score < config.MIN_SCORE:
            continue                              # too weak to be useful
        hits.append({"id": chunk_id, "doc_id": meta["doc_id"], "title": meta["title"],
                     "text": text, "score": round(score, 3)})
    return hits


if __name__ == "__main__":
    tests = [
        ("How do I connect to the VPN?", ["employees"]),
        ("Why am I getting error ERR_123_P?", ["employees"]),
        ("Where is the break-glass admin account stored?", ["employees"]),   # must NOT get admin
        ("Where is the break-glass admin account stored?", ["it-admins"]),
        ("What is on the cafeteria menu today?", ["employees"]),             # irrelevant question
        ("How often do I have to change my password?", ["employees"])
    ]
    for q, groups in tests:
        print(f"\n{q}  {groups}")
        for h in retrieve(q, groups):
            print(f"   {h['score']:.3f}  {h['id']:22} {h['text'][:60]!r}")