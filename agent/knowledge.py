"""Base de connaissances indexée avec LlamaIndex (FAQ, conditions générales...)."""
import hashlib
import re
from pathlib import Path

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import MarkdownNodeParser

from agent.config import Settings as AppSettings

STOPWORDS = set(
    "les des une est sont pour par sur dans avec vos votre nous vous ils elle que qui quoi quel quels quelle "
    "quelles comment est-ce ces cette mon mes ton tes son ses aux pas plus the and are what how".split()
)


class HashingEmbedding(BaseEmbedding):
    """Embedding lexical hors-ligne (hashing trick) : pas de clé API ni de GPU.
    Suffisant pour la démo et les tests ; utiliser OpenAI/HuggingFace en vrai."""

    dim: int = 512

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"\w{3,}", text.lower()):
            if tok in STOPWORDS:
                continue
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vec(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)


def build_embedding(s: AppSettings) -> BaseEmbedding:
    if s.embedding_provider == "openai":
        from llama_index.embeddings.openai import OpenAIEmbedding

        return OpenAIEmbedding(model=s.embedding_model)
    if s.embedding_provider == "huggingface":
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        return HuggingFaceEmbedding(model_name=s.embedding_model)
    return HashingEmbedding()


class KnowledgeBase:
    def __init__(self, directory: str | Path, embed_model: BaseEmbedding, top_k: int = 3):
        Settings.embed_model = embed_model
        docs = [
            Document(text=p.read_text(encoding="utf-8"), metadata={"source": p.name})
            for p in sorted(Path(directory).glob("*.md"))
        ]
        nodes = MarkdownNodeParser().get_nodes_from_documents(docs)
        self.index = VectorStoreIndex(nodes, embed_model=embed_model)
        self.retriever = self.index.as_retriever(similarity_top_k=top_k)
        self.n_nodes = len(nodes)

    def search(self, query: str) -> list[dict]:
        return [
            {"source": r.node.metadata.get("source"), "score": round(float(r.score or 0), 3), "text": r.node.get_content()}
            for r in self.retriever.retrieve(query)
        ]
