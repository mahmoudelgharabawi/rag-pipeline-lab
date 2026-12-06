from pydantic import BaseModel, Field, field_validator


class HistoryMessage(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def role_must_be_known(cls, value: str) -> str:
        if value not in {"user", "assistant"}:
            raise ValueError("role must be user or assistant")
        return value


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    history: list[HistoryMessage]


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    standalone_question: str
    sources: list[str]
    history: list[HistoryMessage]


class SessionResponse(BaseModel):
    session_id: str
    history: list[HistoryMessage]


class HealthResponse(BaseModel):
    status: str
    vector_store: bool


class DocumentUploadResponse(BaseModel):
    filename: str
    chunks: int
    characters: int
    skipped_pages: int
