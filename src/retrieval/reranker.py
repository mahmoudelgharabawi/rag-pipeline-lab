import re

from dotenv import load_dotenv
from langchain_cohere import CohereRerank
from langchain_core.documents import Document

from my_rag.trace import get_logger

load_dotenv()
log = get_logger("my_rag.reranker")


class Reranker:
    """Reorder retrieved chunks with Cohere Rerank and keep the top matches."""

    def __init__(self, model: str = "rerank-english-v3.0", top_n: int = 10):
        self.top_n = top_n
        self.reranker = CohereRerank(model=model, top_n=top_n)

    def run(self, query: str, documents: list[Document]) -> list[Document]:
        if not documents:
            return []
        try:
            return list(self.reranker.compress_documents(documents, query))
        except Exception as exc:
            log.warning(
                "Cohere rerank failed (%s: %s). Ranking by shared words instead.",
                type(exc).__name__,
                exc,
            )
            return keyword_rank(query, documents)[: self.top_n]


def keyword_rank(query: str, documents: list[Document]) -> list[Document]:
    terms = {term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) >= 4}

    def hits(doc: Document) -> int:
        text = doc.page_content.lower()
        return sum(1 for term in terms if term in text)

    return sorted(documents, key=hits, reverse=True)
