from pathlib import Path

from langchain_core.documents import Document

MAX_TEXT_BYTES = 5 * 1024 * 1024


class TextFileError(ValueError):
    """The text file cannot be added to the library."""


def load_text(data: bytes, filename: str) -> Document:
    """Read a UTF-8 text file and keep its file name as the source."""
    if len(data) > MAX_TEXT_BYTES:
        raise TextFileError("Text file must be 5 MB or smaller.")

    name = Path(filename).name
    if not name.lower().endswith(".txt"):
        raise TextFileError("Only .txt files are accepted.")

    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TextFileError("Text files must be UTF-8.") from exc

    paragraphs = [" ".join(line.split()) for line in raw.splitlines()]
    text = "\n".join(paragraph for paragraph in paragraphs if paragraph).strip()
    if not text:
        raise TextFileError("The text file is empty.")

    return Document(page_content=text, metadata={"source": name})
