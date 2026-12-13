"""Chroma semantic retrieval for procurement and vendor-negotiation advice."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


DEFAULT_CORPUS_PATH = (
    Path(__file__).with_name("corpus") / "negotiation-strategy-sft-100k.jsonl"
)
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "agentic_procurement"
RELEVANT_CATEGORIES = {"procurement", "vendor_negotiation"}


def retrieve_procurement_examples(
    query: str,
    limit: int = 3,
    *,
    corpus_path: str | Path = DEFAULT_CORPUS_PATH,
    cache_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return the most relevant procurement/vendor examples from the SFT corpus."""
    import chromadb
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    if limit < 1:
        raise ValueError("limit must be at least 1")

    corpus_path = Path(corpus_path)
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Negotiation corpus not found: {corpus_path}")
    if cache_path is None:
        corpus_key = hashlib.sha256(
            str(corpus_path.resolve()).encode("utf-8")
        ).hexdigest()[:16]
        cache_path = DEFAULT_CACHE_DIR / f"negotiation-strategy-{corpus_key}"
    cache_path = Path(cache_path)

    embedding_function = DefaultEmbeddingFunction()
    client = chromadb.PersistentClient(path=str(cache_path))
    collection = client.get_or_create_collection(
        name="procurement_negotiation_examples",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )
    _ensure_index(corpus_path, collection)

    response = collection.query(
        query_texts=[query],
        n_results=min(limit * 3, max(collection.count(), 1)),
        where={"category": {"$in": sorted(RELEVANT_CATEGORIES)}},
        include=["documents", "metadatas"],
    )

    results = []
    documents = response.get("documents", [[]])[0]
    metadatas = response.get("metadatas", [[]])[0]
    seen_examples = set()
    for document, metadata in zip(documents, metadatas):
        example = dict(metadata or {})
        identity = (example.get("category"), document)
        if identity in seen_examples:
            continue
        seen_examples.add(identity)
        results.append({
            "id": str(example.get("example_id", "")),
            "category": str(example.get("category", "")),
            "context": str(example.get("context", "")),
            "scenario": str(example.get("scenario", "")),
            "advice": document,
        })
        if len(results) == limit:
            break
    return results


def _corpus_fingerprint(corpus_path: Path) -> dict[str, str]:
    source_stat = corpus_path.stat()
    return {
        "corpus_path": str(corpus_path.resolve()),
        "source_size": str(source_stat.st_size),
        "source_mtime_ns": str(source_stat.st_mtime_ns),
    }


def _ensure_index(corpus_path: Path, collection: Any) -> None:
    corpus_fingerprint = _corpus_fingerprint(corpus_path)
    collection_fingerprint = collection.metadata or {}
    if all(
        collection_fingerprint.get(key) == value
        for key, value in corpus_fingerprint.items()
    ):
        return

    existing_ids = collection.get(include=[]).get("ids", [])
    if existing_ids:
        collection.delete(ids=existing_ids)
    ids = []
    documents = []
    metadatas = []
    with corpus_path.open("r", encoding="utf-8") as corpus_file:
        for line_number, line in enumerate(corpus_file, start=1):
            try:
                record: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {corpus_path} at line {line_number}"
                ) from error

            metadata = record.get("metadata") or {}
            category = metadata.get("negotiation_type", "")
            if category not in RELEVANT_CATEGORIES:
                continue

            conversations = record.get("conversations") or []
            prompt = next(
                (
                    str(turn.get("value", ""))
                    for turn in conversations
                    if turn.get("from") == "human"
                ),
                "",
            )
            advice = next(
                (
                    str(turn.get("value", ""))
                    for turn in conversations
                    if turn.get("from") in {"gpt", "assistant"}
                ),
                "",
            )
            if not prompt or not advice:
                continue

            record_id = str(record.get("id", f"{line_number}"))
            ids.append(record_id)
            documents.append(
                f"{prompt}\nNegotiation advice: {advice}"
            )
            metadatas.append({
                "category": category,
                "context": str(metadata.get("context", "")),
                "example_id": record_id,
                "scenario": prompt,
            })

            if len(ids) >= 500:
                collection.add(ids=ids, documents=documents, metadatas=metadatas)
                ids.clear()
                documents.clear()
                metadatas.clear()

    if ids:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
    collection.modify(metadata={
        **corpus_fingerprint,
    })
