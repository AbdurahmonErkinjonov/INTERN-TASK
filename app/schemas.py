from pydantic import BaseModel, Field, field_validator


class DocumentInput(BaseModel):
    id: str
    text: str

    @field_validator("id")
    @classmethod
    def id_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("document id must not be empty")
        return value

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("document text must not be empty or whitespace")
        return value


class IngestRequest(BaseModel):
    documents: list[DocumentInput] = Field(min_length=1)


class IngestResponse(BaseModel):
    ingested: int
    chunks: int


class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty or whitespace")
        return value


class SourceChunk(BaseModel):
    doc_id: str
    chunk_id: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class DocumentSummary(BaseModel):
    id: str
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]
