from fastapi import FastAPI, HTTPException, Response, status

from app import llm
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentsResponse,
    DocumentSummary,
    IngestRequest,
    IngestResponse,
    SourceChunk,
)
from app.store import InMemoryStore


def create_app() -> FastAPI:
    """Return a NEW app with an EMPTY in-memory store.

    The tests call create_app() once per test, so state must not leak
    between app instances (no module-level store).
    """
    app = FastAPI()
    store = InMemoryStore()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest) -> IngestResponse:
        total_chunks = 0
        for doc in payload.documents:
            total_chunks += store.upsert_document(doc.id, doc.text)
        return IngestResponse(ingested=len(payload.documents), chunks=total_chunks)

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        if store.is_empty():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No documents ingested",
            )

        matches = store.search(payload.question, payload.top_k)
        contexts = [chunk.text for chunk, _ in matches]
        answer = llm.generate(payload.question, contexts)
        sources = [
            SourceChunk(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                score=score,
                text=chunk.text,
            )
            for chunk, score in matches
        ]
        return AskResponse(answer=answer, sources=sources)

    @app.get("/documents", response_model=DocumentsResponse)
    def list_documents() -> DocumentsResponse:
        docs = [
            DocumentSummary(id=doc_id, chunks=count)
            for doc_id, count in store.list_documents()
        ]
        return DocumentsResponse(documents=docs)

    @app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(doc_id: str) -> Response:
        if not store.delete_document(doc_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found",
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()
