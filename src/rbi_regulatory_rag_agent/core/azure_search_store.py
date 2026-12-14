"""Azure AI Search backend for the RBI index.

Drop-in replacement for the Chroma collection. AzureSearchCollection exposes the same small surface the
rest of the code already uses (name, count(), query(), get()), so the agent tools, the query pipeline and the
service run unchanged. It adds hybrid_query(): BM25 + vector search fused with RRF inside Azure AI Search,
which replaces the in-memory BM25 index and the local fusion when this backend is active.

Settings (read from the environment / .env):
    AZURE_SEARCH_ENDPOINT   https://<service>.search.windows.net
    AZURE_SEARCH_KEY        admin key; if unset, DefaultAzureCredential (Entra ID) is used instead
    AZURE_SEARCH_INDEX      index name (default: rbi-compliance-chunks)

Smoke test (needs the index to be built):
    python -m rbi_regulatory_rag_agent.core.azure_search_store "KYC periodic updation timeline"
"""
import hashlib
import os
import sys
import time

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchAlgorithmMetric,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery
from dotenv import load_dotenv

load_dotenv()

DEFAULT_INDEX = "rbi-compliance-chunks"
_SELECT = ["chunk_id", "doc_id", "source_file", "page_start", "page_end", "text"]
_PAGE = 1000          # documents per page when reading the whole index (service maximum per request)
_UPLOAD_BATCH = 200   # documents per upload request (keeps each request far below the size limit)

_OPS = {"$eq": "eq", "$ne": "ne", "$gt": "gt", "$gte": "ge", "$lt": "lt", "$lte": "le"}


# ---- helpers -----------------------------------------------------------------------

def _credential():
    key = os.getenv("AZURE_SEARCH_KEY")
    if key:
        return AzureKeyCredential(key)
    from azure.identity import DefaultAzureCredential
    return DefaultAzureCredential()


def _literal(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def to_odata(where: dict | None) -> str | None:
    """Translate a Chroma-style filter into an OData filter.

    Supports plain equality ({"source_file": "x.pdf"}), $eq/$ne/$gt/$gte/$lt/$lte, and $and/$or lists."""
    if not where:
        return None
    clauses = []
    for key, cond in where.items():
        if key in ("$and", "$or"):
            joiner = " and " if key == "$and" else " or "
            clauses.append("(" + joiner.join(to_odata(item) for item in cond) + ")")
        elif isinstance(cond, dict):
            for op, value in cond.items():
                if op not in _OPS:
                    raise ValueError(f"Unsupported filter operator {op!r}")
                clauses.append(f"{key} {_OPS[op]} {_literal(value)}")
        else:
            clauses.append(f"{key} eq {_literal(cond)}")
    return " and ".join(clauses)


def _doc_key(chunk_id: str) -> str:
    """Azure document keys allow only letters, digits, '_', '-' and '='; the real chunk_id is a separate field."""
    return hashlib.sha1(chunk_id.encode("utf-8")).hexdigest()


def _meta(doc: dict) -> dict:
    return {"doc_id": doc["doc_id"], "source_file": doc["source_file"],
            "page_start": doc["page_start"], "page_end": doc["page_end"]}


# ---- the collection adapter ----------------------------------------------------------

class AzureSearchCollection:
    """Read-only view of the Azure AI Search index, shaped like a Chroma collection."""

    def __init__(self, endpoint: str, index_name: str = DEFAULT_INDEX):
        self.name = index_name
        self._client = SearchClient(endpoint=endpoint, index_name=index_name, credential=_credential())

    def count(self) -> int:
        return self._client.get_document_count()

    def query(self, query_embeddings, n_results, where=None, include=None) -> dict:
        """Dense (vector-only) search. Returns Chroma's result shape, with cosine distances."""
        vector_query = VectorizedQuery(vector=list(query_embeddings[0]), k_nearest_neighbors=n_results, fields="vector")
        results = self._client.search(search_text=None, vector_queries=[vector_query],
                                      filter=to_odata(where), select=_SELECT, top=n_results)
        ids, documents, metadatas, distances = [], [], [], []
        for doc in results:
            ids.append(doc["chunk_id"])
            documents.append(doc["text"])
            metadatas.append(_meta(doc))
            # For the cosine metric Azure returns score = (1 + cosine_similarity) / 2,
            # so Chroma's distance (1 - cosine_similarity) is 2 - 2 * score.
            distances.append(2.0 - 2.0 * doc["@search.score"])
        return {"ids": [ids], "documents": [documents], "metadatas": [metadatas], "distances": [distances]}

    def hybrid_query(self, query_text: str, query_vector, top_k: int, where=None, candidates: int = 20):
        """Hybrid search: BM25 on the text + vector search, fused with RRF by the service."""
        from rbi_regulatory_rag_agent.core.retriever import RetrievedChunk
        vector_query = VectorizedQuery(vector=list(query_vector), k_nearest_neighbors=max(top_k, candidates),
                                       fields="vector")
        results = self._client.search(search_text=query_text, vector_queries=[vector_query],
                                      filter=to_odata(where), select=_SELECT, top=top_k)
        return [
            RetrievedChunk(chunk_id=doc["chunk_id"], doc_id=doc["doc_id"], text=doc["text"],
                           source_file=doc["source_file"], page_start=doc["page_start"],
                           page_end=doc["page_end"], score=float(doc["@search.score"]))
            for doc in results
        ]

    def get(self, where=None, include=None) -> dict:
        """Every document matching the filter (all of them when where is None), paged."""
        ids, documents, metadatas = [], [], []
        skip = 0
        while True:
            page = list(self._client.search(search_text="*", filter=to_odata(where), select=_SELECT,
                                            order_by=["chunk_id"], top=_PAGE, skip=skip))
            for doc in page:
                ids.append(doc["chunk_id"])
                documents.append(doc["text"])
                metadatas.append(_meta(doc))
            if len(page) < _PAGE:
                break
            skip += _PAGE
        return {"ids": ids, "documents": documents, "metadatas": metadatas}


# ---- building the index --------------------------------------------------------------

def _build_index(index_name: str, dimensions: int) -> SearchIndex:
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
        SimpleField(name="chunk_id", type=SearchFieldDataType.String, filterable=True, sortable=True),
        SimpleField(name="doc_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="source_file", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="page_start", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="page_end", type=SearchFieldDataType.Int32, filterable=True),
        SearchableField(name="text", type=SearchFieldDataType.String, analyzer_name="standard.lucene"),
        SearchField(name="vector", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True, vector_search_dimensions=dimensions, vector_search_profile_name="vec-profile"),
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw",
                                               parameters=HnswParameters(metric=VectorSearchAlgorithmMetric.COSINE))],
        profiles=[VectorSearchProfile(name="vec-profile", algorithm_configuration_name="hnsw")],
    )
    return SearchIndex(name=index_name, fields=fields, vector_search=vector_search)


def store_corpus_azure(embeddings, chunks, endpoint: str, index_name: str = DEFAULT_INDEX) -> AzureSearchCollection:
    """Recreate the index and upload every chunk with its vector (same wipe-and-rebuild rule as the Chroma store)."""
    prefixes = tuple(p.strip() for p in os.getenv("AZURE_DOC_PREFIXES", "").split(",") if p.strip())
    if prefixes:
        chunks = [c for c in chunks if os.path.basename(c.source_file).startswith(prefixes)]
        keep = {c.chunk_id for c in chunks}
        embeddings = [e for e in embeddings if e.chunk_id in keep]
        if not embeddings:
            raise ValueError(f"AZURE_DOC_PREFIXES {prefixes} matched no chunks.")
        print(f"Azure subset: {len(chunks)} chunks from {len({c.source_file for c in chunks})} documents")
    dimensions = len(embeddings[0].vector)
    index_client = SearchIndexClient(endpoint=endpoint, credential=_credential())
    if index_name in set(index_client.list_index_names()):
        index_client.delete_index(index_name)
    index_client.create_index(_build_index(index_name, dimensions))

    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    documents = []
    for embedding in embeddings:
        chunk = chunks_by_id[embedding.chunk_id]
        documents.append({
            "id": _doc_key(chunk.chunk_id), "chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id,
            "source_file": chunk.source_file, "page_start": chunk.page_start, "page_end": chunk.page_end,
            "text": chunk.text, "vector": embedding.vector,
        })

    client = SearchClient(endpoint=endpoint, index_name=index_name, credential=_credential())
    for start in range(0, len(documents), _UPLOAD_BATCH):
        results = client.upload_documents(documents[start:start + _UPLOAD_BATCH])
        failed = [r.key for r in results if not r.succeeded]
        if failed:
            raise RuntimeError(f"Azure Search rejected {len(failed)} documents, e.g. key {failed[0]}")

    deadline = time.monotonic() + 90
    while client.get_document_count() != len(documents):   # the document count is eventually consistent
        if time.monotonic() > deadline:
            raise ValueError(f"Azure Search count mismatch: expected {len(documents)}, got {client.get_document_count()}")
        time.sleep(2)
    return AzureSearchCollection(endpoint, index_name)


def open_azure_collection(endpoint: str | None = None, index_name: str | None = None) -> AzureSearchCollection:
    """Open the already-built index (read-only). Raises if it is missing or empty."""
    endpoint = endpoint or os.getenv("AZURE_SEARCH_ENDPOINT", "")
    index_name = index_name or os.getenv("AZURE_SEARCH_INDEX", DEFAULT_INDEX)
    if not endpoint:
        raise RuntimeError("AZURE_SEARCH_ENDPOINT is not set.")
    collection = AzureSearchCollection(endpoint, index_name)
    if collection.count() == 0:
        raise RuntimeError("Azure Search index is empty. Run: python -m rbi_regulatory_rag_agent.indexing_pipeline --force")
    return collection


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m rbi_regulatory_rag_agent.core.azure_search_store "your question"')
    from rbi_regulatory_rag_agent.config import EMBEDDING_MODEL_NAME
    from rbi_regulatory_rag_agent.core.embedder import load_model
    from rbi_regulatory_rag_agent.core.retriever import embed_query

    question = " ".join(sys.argv[1:])
    collection = open_azure_collection()
    print(f"index: {collection.name}, documents: {collection.count()}")
    hits = collection.hybrid_query(question, embed_query(question, load_model(EMBEDDING_MODEL_NAME)), top_k=3)
    for hit in hits:
        print(f"\n{hit.score:.4f}  {hit.source_file} p.{hit.page_start}-{hit.page_end}\n{hit.text[:300]}")