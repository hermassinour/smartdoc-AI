"""Environment-driven application configuration."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("SMARTDOC_DATA_DIR", "./data")).expanduser().resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "smartdoc.sqlite3"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
OCR_LANG = os.getenv("OCR_LANG", "eng+fra")
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "30"))


def prepare_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
