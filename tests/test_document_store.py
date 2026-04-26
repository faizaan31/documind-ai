from pathlib import Path

from docintel.services.document_store import DocumentStore


def test_sanitize_and_metadata(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text("{}", encoding="utf-8")

    store = DocumentStore(upload_dir=upload_dir, metadata_db_path=metadata_path)
    saved_path = store.save_upload("../unsafe file name.txt", b"hello world")

    assert saved_path.exists()
    assert ".." not in saved_path.name

    store.save_metadata("abc123", {"filename": "safe.txt", "chunk_count": 1})
    metadata = store.get_metadata("abc123")
    assert metadata is not None
    assert metadata["filename"] == "safe.txt"
