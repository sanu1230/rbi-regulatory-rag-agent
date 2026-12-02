"""Change detection (content hashing) tests: pure functions, no PDFs parsed, no index touched."""
from rbi_regulatory_rag_agent import indexing_pipeline as ip

FILES = [{"source_file": "A.pdf", "sha256": "aaa"}, {"source_file": "B.pdf", "sha256": "bbb"}]


def manifest(files=FILES, strategy="structure_aware", model="bge"):
    return {"chunker_strategy": strategy, "embedding_model": model, "corpus_files": files,
            "corpus_manifest_sha256": ip.aggregate_hash(files)}


def test_no_manifest_needs_build():
    result = ip.detect_changes(None, FILES, "structure_aware", "bge")
    assert result["needs_rebuild"] and result["added"] == ["A.pdf", "B.pdf"]


def test_unchanged_corpus_is_up_to_date():
    result = ip.detect_changes(manifest(), FILES, "structure_aware", "bge")
    assert not result["needs_rebuild"]
    assert result["reason"] == "index is up to date"


def test_added_removed_modified_files_are_reported():
    current = [{"source_file": "A.pdf", "sha256": "CHANGED"}, {"source_file": "C.pdf", "sha256": "ccc"}]
    result = ip.detect_changes(manifest(), current, "structure_aware", "bge")
    assert result["needs_rebuild"]
    assert (result["added"], result["removed"], result["modified"]) == (["C.pdf"], ["B.pdf"], ["A.pdf"])


def test_config_change_forces_rebuild():
    result = ip.detect_changes(manifest(), FILES, "llamaindex_recursive", "bge")
    assert result["needs_rebuild"] and result["config_changed"] == ["chunker_strategy"]


def test_chunker_code_version_change_forces_rebuild():
    m = manifest()
    m["chunker_version"] = "1"
    assert not ip.detect_changes(m, FILES, "structure_aware", "bge", "1")["needs_rebuild"]
    result = ip.detect_changes(m, FILES, "structure_aware", "bge", "2")
    assert result["needs_rebuild"] and result["config_changed"] == ["chunker_version"]


def test_legacy_manifest_falls_back_to_aggregate_hash():
    legacy = manifest()
    del legacy["corpus_files"]
    assert not ip.detect_changes(legacy, FILES, "structure_aware", "bge")["needs_rebuild"]
    assert ip.detect_changes(legacy, FILES[:1], "structure_aware", "bge")["needs_rebuild"]


def test_run_skips_build_when_up_to_date(monkeypatch):
    monkeypatch.setattr(ip, "index_status", lambda strategy: {"up_to_date": True, "built_at_utc": "t", "reason": ""})
    monkeypatch.setattr(ip, "build_index", lambda strategy: (_ for _ in ()).throw(AssertionError("must not build")))
    assert ip.run() is False


def test_force_rebuilds_even_when_up_to_date(monkeypatch):
    built = []
    monkeypatch.setattr(ip, "index_status", lambda strategy: {"up_to_date": True, "built_at_utc": "t", "reason": ""})
    monkeypatch.setattr(ip, "build_index", lambda strategy: built.append(strategy))
    assert ip.run(force=True) is True and built == ["structure_aware"]
