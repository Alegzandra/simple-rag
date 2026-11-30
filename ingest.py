"""
Index the documents in data/ into Chroma.
read each .md file → separate the header (metadata) from the text
→ chunk the text → embed the chunks → store them in Chroma, with their metadata.
"""
from pathlib import Path

import chromadb
from openai import OpenAI

import config

client = OpenAI(base_url=config.OLLAMA_URL, api_key="ollama")


def read_document(path: Path) -> tuple[dict, str]:
    """Split a markdown file into its front-matter metadata and its body text."""
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path.name}: missing front matter")
    end = lines.index("---", 1)                       # the closing --- line
    meta = {}
    for line in lines[1:end]:
        key, value = line.split(":", 1)               # split on the FIRST colon only
        meta[key.strip()] = value.strip().strip('"')
    meta["groups"] = [g.strip() for g in meta["groups"].split(",")]
    body = "\n".join(lines[end + 1:]).strip()
    return meta, body


def chunk(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Split the text into chunks of `size` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(words[start:start + size])
        if start + size >= len(words):
            break
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    """Embed many texts in one call to Ollama."""
    resp = client.embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def group_key(group: str) -> str:
    """ turns a group name into the name of a metadata field
    'it-admins' -> 'grp_it_admins' (simple, safe metadata key names).
    """
    return "grp_" + group.replace("-", "_")


def build_records(data_dir: Path) -> list[dict]:
    """
    turns the files in data/ into a list of chunk records:
    one dictionary per chunk, ready to be stored in Chroma
    :param data_dir: folder containing the data
    :return: dictionary with keys: id, text, metadata
    """
    records = []
    for path in sorted(data_dir.glob("*.md")):
        meta, body = read_document(path)
        doc_id = path.stem                            # file name without .md
        pieces = chunk(body.split(), config.CHUNK_WORDS, config.CHUNK_OVERLAP)
        for i, piece in enumerate(pieces):
            text = f"{meta['title']}\n{' '.join(piece)}"   # title on every chunk keeps context
            metadata = {"doc_id": doc_id, "title": meta["title"], "chunk": i}
            for g in meta["groups"]:
                metadata[group_key(g)] = True          # one flag per allowed group
            records.append({"id": f"{doc_id}#{i}", "text": text, "metadata": metadata})
    return records


def main():
    records = build_records(Path("data"))

    db = chromadb.PersistentClient(path=config.DB_PATH)
    try:
        db.delete_collection(config.COLLECTION)      # simple full rebuild each run (in production we index incrementally)
    except Exception:
        pass
    col = db.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    col.add(
        ids=[r["id"] for r in records],
        documents=[r["text"] for r in records],
        embeddings=embed([r["text"] for r in records]),
        metadatas=[r["metadata"] for r in records],
    )

    print(f"Indexed {len(records)} chunks from {len({r['metadata']['doc_id'] for r in records})} documents")
    for r in records:
        print(f"  {r['id']:22} {r['metadata']}")


if __name__ == "__main__":
    main()