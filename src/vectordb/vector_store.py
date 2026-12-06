from functools import cached_property

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from embeddings.embedder import EMBEDDER_MODEL


class VectorStore:
    def __init__(self, persist_directory="db/chroma_db"):
        self.persist_directory = persist_directory

    @cached_property
    def embedding_model(self):
        return HuggingFaceEmbeddings(model_name=EMBEDDER_MODEL)

    def create(self, chunks):
        """Create and persist ChromaDB vector store"""
        print("Creating embeddings and storing in ChromaDB...")

        print("--- Creating vector store ---")
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            persist_directory=self.persist_directory,
            collection_metadata={"hnsw:space": "cosine"},
        )
        print("--- Finished creating vector store ---")

        print(f"Vector store created and saved to {self.persist_directory}")
        self.db = vector_store
        return vector_store

    def add(self, chunks):
        """Add chunks, replacing any earlier chunks from the same source file."""
        store = self.load()
        sources = {chunk.metadata.get("source") for chunk in chunks}
        for source in sources:
            if not source:
                continue
            found = store.get(where={"source": source})
            ids = found.get("ids") or []
            if ids:
                store.delete(ids=ids)
        store.add_documents(chunks)
        return store

    def load(self):
        """Open the persisted Chroma collection."""
        if getattr(self, "db", None) is not None:
            return self.db

        print(f"Loading vector store from {self.persist_directory}...")
        self.db = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_model,
        )
        return self.db
