# chunker/__init__.py
"""Chunking strategies package. Each strategy lives in its own module and is
never removed when another is added — config.CHUNKER_STRATEGY just picks
which one indexing_pipeline.py runs. See evaluate.py to compare them head-to-head
(python -m rbi_regulatory_rag_agent.core.chunker.evaluate)."""
from rbi_regulatory_rag_agent.core.chunker.common import Chunk
from rbi_regulatory_rag_agent.core.chunker import structure_aware, llamaindex_recursive

# Every registered strategy: name -> chunk_corpus(records, folder, cache_file).
# Add a new entry here (and a new cache path in config.py) whenever a new
# strategy module is added — never delete an existing one.
CHUNKERS = {
    "structure_aware": structure_aware.chunk_corpus,
    "llamaindex_recursive": llamaindex_recursive.chunk_corpus,
}
