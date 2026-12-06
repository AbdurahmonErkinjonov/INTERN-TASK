import pytest
from fastapi.testclient import TestClient

from app import llm
from app.chunking import chunk_text
from app.main import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


def test_chunk_text_empty_and_whitespace():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []


def test_chunk_text_short_and_exact_fit():
    assert chunk_text("hello   world\nfrom   rag", size=10, overlap=2) == [
        "hello world from rag"
    ]
    words = " ".join(f"w{i}" for i in range(5))
    assert chunk_text(words, size=5, overlap=2) == [words]


def test_chunk_text_no_trailing_chunk_on_exact_boundary():
    # 8 words with size=5, overlap=2 -> step=3: [0..4], [3..7] (ends at last word)
    words = " ".join(f"w{i}" for i in range(8))
    assert chunk_text(words, size=5, overlap=2) == [
        "w0 w1 w2 w3 w4",
        "w3 w4 w5 w6 w7",
    ]


def test_chunk_text_zero_overlap_and_size_one():
    assert chunk_text("a b c d", size=2, overlap=0) == ["a b", "c d"]
    assert chunk_text("a b c", size=1, overlap=0) == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-3, 0), (5, -1), (5, 5), (5, 7)],
)
def test_chunk_text_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some words", size=size, overlap=overlap)
    with pytest.raises(ValueError):
        chunk_text("", size=size, overlap=overlap)


def test_ingest_validation_errors(client):
    assert client.post("/ingest", json={}).status_code == 422
    assert client.post("/ingest", json={"documents": []}).status_code == 422
    assert (
        client.post("/ingest", json={"documents": [{"id": "", "text": "hello"}]}).status_code
        == 422
    )
    assert (
        client.post("/ingest", json={"documents": [{"id": "   ", "text": "hello"}]}).status_code
        == 422
    )
    assert (
        client.post("/ingest", json={"documents": [{"id": "d1", "text": ""}]}).status_code
        == 422
    )
    assert (
        client.post("/ingest", json={"documents": [{"id": "d1", "text": "  \n\t "}]}).status_code
        == 422
    )


def test_ingest_replace_and_list_sorted(client):
    long_text = " ".join(f"word{i}" for i in range(55))
    r = client.post(
        "/ingest",
        json={
            "documents": [
                {"id": "zebra", "text": long_text},
                {"id": "alpha", "text": "short doc"},
            ]
        },
    )
    assert r.status_code == 200
    assert r.json() == {"ingested": 2, "chunks": 3}

    docs = client.get("/documents")
    assert docs.status_code == 200
    assert docs.json() == {
        "documents": [
            {"id": "alpha", "chunks": 1},
            {"id": "zebra", "chunks": 2},
        ]
    }

    # Replace zebra with a 1-chunk doc
    r = client.post(
        "/ingest",
        json={"documents": [{"id": "zebra", "text": "replaced single chunk"}]},
    )
    assert r.status_code == 200
    assert r.json() == {"ingested": 1, "chunks": 1}

    assert client.get("/documents").json() == {
        "documents": [
            {"id": "alpha", "chunks": 1},
            {"id": "zebra", "chunks": 1},
        ]
    }


def test_ask_errors_and_ranking(client):
    # Empty store -> 404
    assert client.post("/ask", json={"question": "anything"}).status_code == 404

    # Invalid question / top_k -> 422 even when empty
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "ok", "top_k": 0}).status_code == 422
    assert client.post("/ask", json={"question": "ok", "top_k": 11}).status_code == 422

    client.post(
        "/ingest",
        json={
            "documents": [
                {"id": "python", "text": "Python is great for backend APIs and FastAPI."},
                {"id": "dogs", "text": "Dogs bark loudly and chase tennis balls."},
                {"id": "cats", "text": "Cats purr softly while sleeping on sofas."},
            ]
        },
    )

    r = client.post("/ask", json={"question": "Tell me about FastAPI backend", "top_k": 2})
    assert r.status_code == 200
    body = r.json()
    assert len(body["sources"]) == 2
    assert body["sources"][0]["doc_id"] == "python"
    assert body["sources"][0]["chunk_id"] == "python:0"
    assert body["sources"][0]["score"] >= body["sources"][1]["score"]
    expected_answer = llm.generate(
        "Tell me about FastAPI backend",
        [s["text"] for s in body["sources"]],
    )
    assert body["answer"] == expected_answer


def test_delete_document_lifecycle(client):
    assert client.delete("/documents/missing").status_code == 404

    client.post(
        "/ingest",
        json={
            "documents": [
                {"id": "d1", "text": "Apples are red fruit."},
                {"id": "d2", "text": "Bananas are yellow fruit."},
            ]
        },
    )

    r = client.delete("/documents/d1")
    assert r.status_code == 204
    assert r.content == b""

    # Deleting again gives 404
    assert client.delete("/documents/d1").status_code == 404

    # d1 no longer appears in /documents or /ask
    assert client.get("/documents").json() == {"documents": [{"id": "d2", "chunks": 1}]}
    ask_res = client.post("/ask", json={"question": "apples", "top_k": 5}).json()
    assert all(src["doc_id"] != "d1" for src in ask_res["sources"])

    # Delete remaining doc -> /ask returns 404 again
    assert client.delete("/documents/d2").status_code == 204
    assert client.post("/ask", json={"question": "fruit"}).status_code == 404


def test_app_instances_do_not_share_state():
    c1 = TestClient(create_app())
    c2 = TestClient(create_app())

    c1.post("/ingest", json={"documents": [{"id": "doc1", "text": "Isolated store"}]})
    assert c1.get("/documents").json() == {"documents": [{"id": "doc1", "chunks": 1}]}
    assert c2.get("/documents").json() == {"documents": []}
    assert c2.post("/ask", json={"question": "Isolated"}).status_code == 404
