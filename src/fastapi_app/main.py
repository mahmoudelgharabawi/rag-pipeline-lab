import sys
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from fastapi_app.models import (
    ChatRequest,
    ChatResponse,
    DocumentUploadResponse,
    HealthResponse,
    SessionResponse,
)
from ingestion.pdf_loader import PdfTextError, load_pdf
from ingestion.text_loader import TextFileError, load_text
from fastapi_app.sessions import SessionStore
from my_rag.rag import RAGPipeline
from my_rag.trace import get_logger
from vectordb.vector_store import VectorStore

log = get_logger("my_rag.api")

ROOT = SRC.parent
DB_PATH = ROOT / "db" / "chroma_db"

app = FastAPI(title="my_rag")
sessions = SessionStore()
_pipeline: RAGPipeline | None = None
_pipeline_lock = Lock()


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            DB_PATH.mkdir(parents=True, exist_ok=True)
            log.info("Preparing the assistant. The local model loads once on first use.")
            _pipeline = RAGPipeline(VectorStore(persist_directory=str(DB_PATH)))
            log.info("Assistant ready. Vector store: %s", DB_PATH)
        return _pipeline


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", vector_store=DB_PATH.exists())


@app.get("/sessions/{session_id}", response_model=SessionResponse)
def read_session(session_id: str):
    return SessionResponse(session_id=session_id, history=sessions.get(session_id))


@app.delete("/sessions/{session_id}", response_model=SessionResponse)
def delete_session(session_id: str):
    sessions.clear(session_id)
    return SessionResponse(session_id=session_id, history=[])


@app.post("/documents", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "upload.pdf"
    data = await file.read()
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".pdf":
            document, skipped_pages = load_pdf(data, filename)
        elif suffix == ".txt":
            document = load_text(data, filename)
            skipped_pages = 0
        else:
            raise HTTPException(status_code=400, detail="Upload a PDF or a .txt file.")
        chunks = get_pipeline().ingest(document)
    except (PdfTextError, TextFileError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return DocumentUploadResponse(
        filename=document.metadata["source"],
        chunks=len(chunks),
        characters=len(document.page_content),
        skipped_pages=skipped_pages,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message is empty.")

    session_id = body.session_id
    history = [item.model_dump() for item in body.history]
    log.info("POST /chat session=%s history=%s question=%s", session_id, len(history), message)
    try:
        result = get_pipeline().chat(message, history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = sessions.replace(
        session_id,
        [
            *history,
            {"role": "user", "content": message},
            {"role": "assistant", "content": result["answer"]},
        ],
    )
    sources = []
    for doc in result["documents"]:
        source = doc.metadata.get("source")
        if source and source not in sources and "docs" not in Path(source).parts:
            sources.append(source)

    log.info("POST /chat done sources=%s", sources)
    return ChatResponse(
        session_id=session_id,
        answer=result["answer"],
        standalone_question=result["standalone_question"],
        sources=sources,
        history=updated,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
