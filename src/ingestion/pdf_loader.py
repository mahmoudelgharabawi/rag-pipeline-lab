from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 30


class PdfTextError(ValueError):
    """The PDF cannot be turned into text."""


def load_pdf(data: bytes, filename: str) -> tuple[Document, int]:
    """Extract text from a PDF. Images and graphs are skipped."""
    if len(data) > MAX_PDF_BYTES:
        raise PdfTextError("PDF must be 5 MB or smaller.")

    name = Path(filename).name
    if not name.lower().endswith(".pdf"):
        raise PdfTextError("Only PDF files are accepted.")

    try:
        reader = PdfReader(BytesIO(data))
    except PdfReadError as exc:
        raise PdfTextError("This file is not a readable PDF.") from exc

    if reader.is_encrypted:
        raise PdfTextError("Encrypted PDFs are not supported.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise PdfTextError(f"PDF must be {MAX_PDF_PAGES} pages or fewer.")

    pages = []
    skipped = 0
    for page in reader.pages:
        text = " ".join((page.extract_text() or "").split())
        if not text:
            skipped += 1
            continue
        pages.append(text)

    if not pages:
        raise PdfTextError(
            "No text found. Images and graphs are not read from the PDF."
        )

    document = Document(page_content="\n\n".join(pages), metadata={"source": name})
    return document, skipped
