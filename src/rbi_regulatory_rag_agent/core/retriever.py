"""Retrieval: hybrid search (BM25 keywords + dense vectors, fused with Reciprocal Rank Fusion).

- Dense (bge-small via Chroma) matches *meaning*: paraphrases, synonyms.
- BM25 (rank-bm25) matches *exact terms*, weighting rare ones: circular numbers
  (DOR.RRC.REC.302/...), clause numbers, headings such as "Repeal", acronyms (KFS, PMLA).
- RRF merges the two ranked lists: score(chunk) = sum over lists of 1 / (RRF_K + rank).
  It uses ranks, not raw scores, so BM25 scores and cosine similarities need no calibration.
  (Same fusion as LangChain's EnsembleRetriever.)

The BM25 index is built in memory from the Chroma collection on first use (~3k chunks: about a second)
and cached per collection, so nothing extra is stored on disk and it can never drift from the vector index.
"""
from dataclasses import dataclass
import hashlib
import re

from sentence_transformers import SentenceTransformer
import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

from rbi_regulatory_rag_agent.config import RETRIEVAL_MODE, HYBRID_CANDIDATES, RRF_K

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    source_file: str
    page_start: int
    page_end: int
    score: float

    @property
    def source_id(self) -> str:
        """Short, stable citation ID (e.g. S-3fa9c) the LLM cites instead of copying long file names."""
        return "S-" + hashlib.sha1(self.chunk_id.encode("utf-8")).hexdigest()[:5]

    @property
    def citation(self) -> str:
        """Human-readable citation shown to the user."""
        return f"[{self.source_file} p.{self.page_start}-{self.page_end}]"


def embed_query(query: str, model: SentenceTransformer) -> list[float]:
    """Embeds a user query with the BGE query-instruction prefix."""
    vector = model.encode(QUERY_INSTRUCTION + query)
    return vector.tolist()


def retrieve(collection: chromadb.Collection, query_vector: list[float], top_k: int, where: dict | None = None) -> list[RetrievedChunk]:
    """Queries the vector store and returns the top_k most relevant chunks (optionally metadata-filtered)."""
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for chunk_id, text, metadata, distance in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        retrieved.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                doc_id=metadata["doc_id"],
                text=text,
                source_file=metadata["source_file"],
                page_start=metadata["page_start"],
                page_end=metadata["page_end"],
                score=1 - distance,
            )
        )
    return retrieved


def validate_retrieved(retrieved: list[RetrievedChunk]) -> None:
    """Sanity-checks the retrieved chunks before returning them to the caller."""
    if not retrieved:
        raise ValueError("No chunks retrieved.")

    chunk_ids = [r.chunk_id for r in retrieved]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk_id in retrieved results.")

    for r in retrieved:
        if not np.isfinite(r.score):
            raise ValueError(f"Non-finite score for chunk {r.chunk_id}: {r.score}")

    scores = [r.score for r in retrieved]
    if scores != sorted(scores, reverse=True):
        raise ValueError("Retrieved chunks are not sorted by descending score.")

# ---- BM25 keyword index --------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+(?:[./\-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were what which "
    "who will with shall may any such under".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Identifiers like dor.rrc.rec.302/33-01-010 are kept whole AND split into parts,
    so both the exact identifier and its pieces can match."""
    tokens = []
    for token in _TOKEN.findall(text.lower()):
        tokens.append(token)
        if any(sep in token for sep in "./-"):
            tokens.extend(part for part in re.split(r"[./\-]", token) if part)
    return [t for t in tokens if t not in _STOPWORDS]


class BM25Index:
    """In-memory BM25 over every chunk in a collection, with the same metadata as Chroma."""

    def __init__(self, collection: chromadb.Collection):
        data = collection.get(include=["documents", "metadatas"])
        self.ids, self.texts, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])

    def search(self, query: str, top_k: int, where: dict | None = None) -> list[RetrievedChunk]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1]
        hits = []
        for i in order:
            if scores[i] <= 0 or len(hits) == top_k:
                break
            if where and any(self.metas[i].get(k) != v for k, v in where.items()):
                continue
            m = self.metas[i]
            hits.append(RetrievedChunk(self.ids[i], m["doc_id"], self.texts[i], m["source_file"],
                                       m["page_start"], m["page_end"], float(scores[i])))
        return hits


_BM25_CACHE: dict[tuple, BM25Index] = {}


def bm25_index(collection: chromadb.Collection) -> BM25Index:
    key = (id(collection), collection.name, collection.count())
    if key not in _BM25_CACHE:
        _BM25_CACHE[key] = BM25Index(collection)
    return _BM25_CACHE[key]


def _simple_where(where: dict | None) -> bool:
    """BM25 filtering supports plain equality filters such as {"source_file": "x.pdf"}."""
    return where is None or all(not k.startswith("$") and not isinstance(v, dict) for k, v in where.items())


def reciprocal_rank_fusion(ranked_lists: list[list[RetrievedChunk]], k: int = RRF_K) -> list[RetrievedChunk]:
    """Merge ranked lists by summing 1 / (k + rank). Returns chunks sorted by fused score."""
    fused: dict[str, float] = {}
    first_seen: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(chunk.chunk_id, chunk)
    ordered = sorted(fused, key=fused.get, reverse=True)
    return [RetrievedChunk(**{**first_seen[cid].__dict__, "score": fused[cid]}) for cid in ordered]


# ---- public entry point ----------------------------------------------------------

def search(query: str, collection: chromadb.Collection, model: SentenceTransformer, top_k: int,
           where: dict | None = None, mode: str = RETRIEVAL_MODE) -> list[RetrievedChunk]:
    """Retrieve the top_k chunks for a query (hybrid by default), then validate them."""
    if mode == "dense" or not _simple_where(where):
        retrieved = retrieve(collection, embed_query(query, model), top_k, where)
    elif mode == "hybrid" and hasattr(collection, "hybrid_query"):
        retrieved = collection.hybrid_query(query, embed_query(query, model), top_k, where, HYBRID_CANDIDATES)
    elif mode == "hybrid":
        candidates = max(top_k, HYBRID_CANDIDATES)
        dense = retrieve(collection, embed_query(query, model), min(candidates, collection.count()), where)
        keyword = bm25_index(collection).search(query, candidates, where)
        retrieved = reciprocal_rank_fusion([dense, keyword])[:top_k]
    else:
        raise ValueError(f"Unknown retrieval mode {mode!r}; use 'hybrid' or 'dense'")
    validate_retrieved(retrieved)
    return retrieved
