"""Part D: Build persistent ChromaDB cosine index over data/help_center.json."""

import json
import random
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

SEED = 42
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def build_index(
    help_center_path: str | Path = "data/help_center.json",
    chroma_dir: str | Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBED_MODEL_NAME,
) -> tuple[chromadb.Collection, SentenceTransformer]:
    """Index all help-center docs formatted strictly as '<doc_id>: <text>' into ChromaDB."""
    random.seed(SEED)
    np.random.seed(SEED)

    docs = json.loads(Path(help_center_path).read_text(encoding="utf-8"))
    ids = [str(d["doc_id"]) for d in docs]
    texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    metadatas = [{"doc_id": str(d["doc_id"]), "raw_text": str(d["text"])} for d in docs]

    embedder = SentenceTransformer(model_name)
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    assert collection.count() == len(docs), (
        f"Expected {len(docs)} indexed docs, got {collection.count()}"
    )
    return collection, embedder


def main() -> None:
    collection, embedder = build_index()
    print(f"Indexed {collection.count()} documents into '{CHROMA_DIR}/{COLLECTION_NAME}' (cosine space).")

    sanity_query = "What does ZPOL-GC-04 say?"
    q_emb = embedder.encode([sanity_query], normalize_embeddings=True, show_progress_bar=False).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=3)
    print(f"Sanity retrieval for '{sanity_query}':")
    for rank, (doc_id, dist, doc_text) in enumerate(
        zip(res["ids"][0], res["distances"][0], res["documents"][0]), start=1
    ):
        cos_sim = 1.0 - float(dist)
        print(f"  {rank}. {doc_id} (sim={cos_sim:.4f}) -> {doc_text}")


if __name__ == "__main__":
    main()
