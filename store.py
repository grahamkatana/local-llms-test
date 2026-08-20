from dataclasses import dataclass
import numpy as np


@dataclass
class Chunk:
    doc_name: str
    text: str
    embedding: list[float]
    index: int


@dataclass
class Document:
    name: str
    chunk_count: int
    size_bytes: int


class InMemoryStore:
    def __init__(self):
        self._chunks: list[Chunk] = []
        self._docs: dict[str, Document] = {}

    def add_document(
        self,
        name: str,
        chunks: list[str],
        embeddings: list[list[float]],
        size_bytes: int = 0,
    ) -> None:
        self.remove_document(name)
        for i, (text, emb) in enumerate(zip(chunks, embeddings)):
            self._chunks.append(Chunk(doc_name=name, text=text, embedding=emb, index=i))
        self._docs[name] = Document(name=name, chunk_count=len(chunks), size_bytes=size_bytes)

    def remove_document(self, name: str) -> bool:
        self._chunks = [c for c in self._chunks if c.doc_name != name]
        existed = name in self._docs
        self._docs.pop(name, None)
        return existed

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[Chunk]:
        if not self._chunks:
            return []
        q = np.array(query_embedding, dtype=np.float32)
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        matrix = np.array([c.embedding for c in self._chunks], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
        scores = (matrix / norms) @ q_norm
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self._chunks[i] for i in top_indices if scores[i] > 0.0]

    def list_documents(self) -> list[Document]:
        return list(self._docs.values())

    def is_empty(self) -> bool:
        return len(self._chunks) == 0

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)
