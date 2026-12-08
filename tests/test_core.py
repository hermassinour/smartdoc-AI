import io
import numpy as np
import fitz
import pytest

from smartdoc.chunking import chunk_pages
from smartdoc.extraction import PageText, extract_document


def test_chunks_keep_page_numbers_and_overlap():
    pages = [PageText(2, "hello " * 100), PageText(3, "world " * 100)]
    chunks = chunk_pages(pages, chunk_size=100, overlap=20)
    assert len(chunks) > 2
    assert set(c.page for c in chunks) == {2, 3}
    assert all(len(c.text) <= 100 for c in chunks)


def test_invalid_chunk_parameters():
    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "test")], chunk_size=50, overlap=50)


def test_txt_extraction():
    pages = extract_document("note.txt", "Bonjour le monde".encode(), enable_ocr=False)
    assert pages[0].page == 1
    assert "Bonjour" in pages[0].text


def test_pdf_extraction():
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Hello from a PDF document")
    data = pdf.tobytes()
    pdf.close()
    pages = extract_document("test.pdf", data, enable_ocr=False)
    assert pages and "Hello from a PDF" in pages[0].text


def test_persistence_and_cosine_search(tmp_path, monkeypatch):
    import smartdoc.config as cfg
    import smartdoc.storage as storage
    import smartdoc.ai as ai
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(cfg, "DB_PATH", tmp_path / "docs.sqlite3")
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "docs.sqlite3")
    monkeypatch.setattr(storage, "prepare_dirs", cfg.prepare_dirs)
    storage.initialize()
    chunks = chunk_pages([PageText(1, "Apples are red."), PageText(2, "Bananas are yellow.")])
    class DummyEmbedder:
        model_name = "test-embedding"
        def encode(self, texts):
            return np.array([[1., 0.] if "apple" in t.lower() else [0., 1.] for t in texts], dtype=np.float32)
    embedder = DummyEmbedder()
    record, is_new = storage.add_document("fruit.txt", b"unique text", [PageText(1, "a"), PageText(2, "b")], chunks,
                                          embedder.encode([c.text for c in chunks]), embedder.model_name)
    assert is_new
    assert len(storage.list_documents()) == 1
    result = ai.search("apple", [record["id"]], embedder, top_k=1)
    assert result[0]["page"] == 1
    duplicate, is_new = storage.add_document("other.txt", b"unique text", [], [], [], embedder.model_name)
    assert not is_new
    assert duplicate["id"] == record["id"]
    storage.delete_document(record["id"])
    assert not storage.list_documents()
