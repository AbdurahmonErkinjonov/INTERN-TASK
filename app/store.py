from dataclasses import dataclass

from app import llm
from app.chunking import chunk_text


def _dot_product(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(slots=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    embedding: list[float]


class InMemoryStore:
    """Per-app in-memory store mapping document IDs to their embedded chunks."""

    def __init__(self) -> None:
        self._docs: dict[str, list[Chunk]] = {}

    def upsert_document(self, doc_id: str, text: str) -> int:
        texts = chunk_text(text)
        chunks = [
            Chunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}:{idx}",
                text=piece,
                embedding=llm.embed(piece),
            )
            for idx, piece in enumerate(texts)
        ]
        # Assigning directly replaces any earlier version of this document.
        self._docs[doc_id] = chunks
        return len(chunks)

    def delete_document(self, doc_id: str) -> bool:
        return self._docs.pop(doc_id, None) is not None

    def list_documents(self) -> list[tuple[str, int]]:
        return [(doc_id, len(self._docs[doc_id])) for doc_id in sorted(self._docs)]

    def is_empty(self) -> bool:
        return not self._docs

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        query_vec = llm.embed(query)
        scored: list[tuple[Chunk, float]] = []
        for chunks in self._docs.values():
            for chunk in chunks:
                score = _dot_product(query_vec, chunk.embedding)
                scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
