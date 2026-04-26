import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain.schema import Document
from pypdf import PdfReader


class DocumentStore:
    supported_suffixes = {".txt", ".md", ".rst", ".pdf"}

    def __init__(self, upload_dir: Path, metadata_db_path: Path):
        self.upload_dir = upload_dir
        self.metadata_db_path = metadata_db_path

    def save_upload(self, filename: str, content: bytes) -> Path:
        safe_name = self._sanitize_name(filename)
        stored_name = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{safe_name}"
        destination = self.upload_dir / stored_name
        destination.write_bytes(content)
        return destination

    def load_document(self, file_path: Path, content: bytes) -> Document:
        suffix = file_path.suffix.lower()
        if suffix not in self.supported_suffixes:
            raise ValueError(f"Unsupported file type: {suffix}")

        text = self._extract_text(content, suffix)
        doc_id = hashlib.sha256(content).hexdigest()
        metadata = {
            "doc_id": doc_id,
            "filename": file_path.name,
            "suffix": suffix,
            "source_path": str(file_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "size_bytes": len(content),
        }
        return Document(page_content=text, metadata=metadata)

    def save_metadata(self, doc_id: str, payload: Dict[str, Any]) -> None:
        db = self._read_db()
        db[doc_id] = payload
        self.metadata_db_path.write_text(json.dumps(db, indent=2), encoding="utf-8")

    def get_metadata(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self._read_db().get(doc_id)

    def list_metadata(self) -> List[Dict[str, Any]]:
        return [{"doc_id": doc_id, **payload} for doc_id, payload in self._read_db().items()]

    def delete_metadata(self, doc_id: str) -> bool:
        db = self._read_db()
        if doc_id not in db:
            return False
        db.pop(doc_id)
        self.metadata_db_path.write_text(json.dumps(db, indent=2), encoding="utf-8")
        return True

    def clear_metadata(self) -> None:
        self.metadata_db_path.write_text("{}", encoding="utf-8")

    def _read_db(self) -> Dict[str, Any]:
        raw = self.metadata_db_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        return json.loads(raw)

    def _extract_text(self, content: bytes, suffix: str) -> str:
        if suffix == ".pdf":
            reader = PdfReader(self._bytes_to_stream(content))
            pages: list[str] = []
            for page_index, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                page_text = page_text.strip()
                if page_text:
                    pages.append(f"[Page {page_index + 1}]\n{page_text}")
            return "\n\n".join(pages)
        return content.decode("utf-8", errors="ignore")

    @staticmethod
    def _bytes_to_stream(content: bytes):
        import io

        return io.BytesIO(content)

    @staticmethod
    def _sanitize_name(filename: str) -> str:
        clean = Path(filename).name
        clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", clean)
        if "." not in clean:
            clean += ".txt"
        return clean
