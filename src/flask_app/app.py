import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from threading import Lock
from uuid import uuid4

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.exceptions import RequestEntityTooLarge

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from ingestion.pdf_loader import MAX_PDF_BYTES

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-chat-secret")
app.config["MAX_CONTENT_LENGTH"] = MAX_PDF_BYTES
_histories: dict[str, list[dict]] = {}
_history_lock = Lock()


def ensure_session_id() -> str:
    session_id = session.get("session_id")
    if not session_id:
        session_id = uuid4().hex
        session["session_id"] = session_id
    return session_id


def stored_history(session_id: str) -> list[dict]:
    with _history_lock:
        return list(_histories.get(session_id, []))


def save_history(session_id: str, history: list[dict]) -> None:
    with _history_lock:
        _histories[session_id] = list(history)


def posted_history() -> list[dict]:
    raw = request.form.get("history", "").strip()
    if not raw:
        return stored_history(ensure_session_id())
    history = json.loads(raw)
    if not isinstance(history, list):
        raise ValueError("history must be a list")
    return history


def api(method: str, path: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        FASTAPI_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.loads(response.read().decode()), None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()
        return None, error_message(body) or str(exc.reason)
    except urllib.error.URLError as exc:
        return None, "The assistant service is not running. Start it, then try again."


def error_message(body: str) -> str:
    try:
        detail = json.loads(body).get("detail", body)
    except json.JSONDecodeError:
        return body
    if isinstance(detail, list):
        return "; ".join(str(item) for item in detail)
    return str(detail)


def api_document(filename: str, data: bytes):
    boundary = uuid4().hex
    content_type = "application/pdf" if filename.lower().endswith(".pdf") else "text/plain"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    body = head + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        FASTAPI_URL + "/documents",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.loads(response.read().decode()), None
    except urllib.error.HTTPError as exc:
        return None, error_message(exc.read().decode()) or str(exc.reason)
    except urllib.error.URLError as exc:
        return None, "The assistant service is not running. Start it, then try again."


def render_page(error=None, notice=None, **extra):
    session_id = extra.get("session_id") or ensure_session_id()
    history = extra.get("history", stored_history(session_id))
    return render_template(
        "chat.html",
        session_id=session_id,
        history=history,
        error=error,
        notice=notice,
        can_ask=bool(session.get("has_document")),
        standalone_question=extra.get("standalone_question"),
        sources=extra.get("sources"),
    )


@app.get("/")
def index():
    return render_page()


@app.post("/upload")
def upload():
    session_id = ensure_session_id()
    upload_file = request.files.get("document")
    if upload_file is None or not upload_file.filename:
        return render_page(session_id=session_id, error="Choose a PDF or a text file before adding it to the library.")

    filename = Path(upload_file.filename).name
    if Path(filename).suffix.lower() not in {".pdf", ".txt"}:
        return render_page(session_id=session_id, error="Add a PDF or a .txt file. Other file types are not read.")

    data = upload_file.read()
    if len(data) > MAX_PDF_BYTES:
        return render_page(
            session_id=session_id,
            error="That file is larger than 5 MB. Choose a smaller file.",
        )

    payload, error = api_document(filename, data)
    if error:
        return render_page(session_id=session_id, error=error)

    skipped = payload["skipped_pages"]
    notice = (
        f"{payload['filename']} is ready. "
        f"We stored {payload['chunks']} searchable passages from the text."
    )
    if skipped:
        notice += (
            f" {skipped} page(s) had no selectable text, so pictures and charts "
            "on those pages were left out."
        )
    session["has_document"] = True
    return render_page(session_id=session_id, notice=notice)


@app.errorhandler(RequestEntityTooLarge)
def pdf_too_large(_exc):
    return render_page(error="That file is larger than 5 MB. Choose a smaller file."), 413


def json_requested() -> bool:
    return "application/json" in request.headers.get("Accept", "")


@app.post("/send")
def send():
    message = request.form.get("message", "").strip()
    session_id = request.form.get("session_id") or ensure_session_id()
    as_json = json_requested()
    if not session.get("has_document"):
        error = "Add a PDF or a text file to the library before asking a question."
        if as_json:
            return jsonify(error=error), 400
        return render_page(session_id=session_id, error=error)
    if not message:
        if as_json:
            return jsonify(error="Enter a question before sending."), 400
        return redirect(url_for("index"))

    try:
        history = posted_history()
    except ValueError as exc:
        if as_json:
            return jsonify(error=str(exc)), 400
        return render_page(session_id=session_id, error=str(exc))

    payload, error = api(
        "POST",
        "/chat",
        {"session_id": session_id, "message": message, "history": history},
    )
    if error:
        if as_json:
            return jsonify(error=error, history=history), 400
        return render_page(session_id=session_id, history=history, error=error)

    session["session_id"] = payload["session_id"]
    save_history(payload["session_id"], payload["history"])
    if as_json:
        return jsonify(
            session_id=payload["session_id"],
            answer=payload["answer"],
            standalone_question=payload["standalone_question"],
            sources=payload["sources"],
            history=payload["history"],
        )
    return render_page(
        session_id=payload["session_id"],
        history=payload["history"],
        standalone_question=payload["standalone_question"],
        sources=payload["sources"],
    )


@app.post("/reset")
def reset():
    session_id = session.get("session_id")
    if session_id:
        api("DELETE", f"/sessions/{session_id}")
        save_history(session_id, [])
    session.pop("session_id", None)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
