from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from vectordb.vector_store import VectorStore


def from_docs_folder(source: str) -> bool:
    """True when a chunk was indexed from the docs folder."""
    normalized = (source or "").replace("\\", "/")
    parts = [part.lower() for part in normalized.split("/") if part not in {"", "."}]
    return "docs" in parts


class HybridRetriever:
    """Semantic search plus BM25, merged with EnsembleRetriever."""

    def __init__(
        self,
        vector_store: VectorStore,
        k: int = 15,
        weights: tuple[float, float] = (0.7, 0.3),
    ):
        store = vector_store.load()
        self._drop_docs_folder(store)
        documents = self._load_documents(store)
        if not documents:
            raise ValueError("Vector store has no uploaded documents for BM25.")

        sources = sorted({doc.metadata.get("source") for doc in documents if doc.metadata.get("source")})
        search_kwargs = {"k": k}
        if len(sources) == 1:
            search_kwargs["filter"] = {"source": sources[0]}
        elif sources:
            search_kwargs["filter"] = {"source": {"$in": sources}}

        vector_retriever = store.as_retriever(search_kwargs=search_kwargs)
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = k

        self.retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=list(weights),
        )

    @staticmethod
    def _drop_docs_folder(store) -> None:
        stored = store.get(include=["metadatas"])
        ids = stored.get("ids") or []
        metadatas = stored.get("metadatas") or []
        drop = [
            chunk_id
            for chunk_id, metadata in zip(ids, metadatas)
            if from_docs_folder((metadata or {}).get("source", ""))
        ]
        if drop:
            store.delete(ids=drop)

    @staticmethod
    def _load_documents(store) -> list[Document]:
        stored = store.get(include=["documents", "metadatas"])
        texts = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        documents = []
        for text, metadata in zip(texts, metadatas):
            metadata = metadata or {}
            if not text or from_docs_folder(metadata.get("source", "")):
                continue
            documents.append(Document(page_content=text, metadata=metadata))
        return documents

    def run(self, query: str) -> list[Document]:
        documents = self.retriever.invoke(query)
        return [doc for doc in documents if not from_docs_folder(doc.metadata.get("source", ""))]
