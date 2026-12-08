"""Extract searchable text, with optional OCR for scanned PDFs and images."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import fitz
from docx import Document
from PIL import Image

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class PageText:
    page: int
    text: str
    ocr_used: bool = False


def _ocr_image(image: Image.Image, language: str, tesseract_cmd: str) -> str:
    try:
        import pytesseract
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        return pytesseract.image_to_string(image, lang=language).strip()
    except Exception as exc:
        raise RuntimeError(
            "OCR is unavailable. Install Tesseract OCR and its required language packs, "
            "then configure TESSERACT_CMD / OCR_LANG. Original error: " + str(exc)
        ) from exc


def extract_document(filename: str, data: bytes, enable_ocr: bool = True,
                     language: str = "eng+fra", tesseract_cmd: str = "") -> list[PageText]:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    if extension == ".pdf":
        pages = []
        with fitz.open(stream=data, filetype="pdf") as pdf:
            for i, page in enumerate(pdf):
                raw = page.get_text("text", sort=True).strip()
                used_ocr = False
                if enable_ocr and len(raw) < 40:
                    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    image = Image.open(BytesIO(pixmap.tobytes("png")))
                    ocr = _ocr_image(image, language, tesseract_cmd)
                    if len(ocr) > len(raw):
                        raw = ocr
                        used_ocr = True
                if raw:
                    pages.append(PageText(i + 1, raw, used_ocr))
        return pages

    if extension == ".docx":
        document = Document(BytesIO(data))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n".join(paragraphs).strip()
        return [PageText(1, text)] if text else []

    if extension in {".txt", ".md"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        return [PageText(1, text)] if text.strip() else []

    image = Image.open(BytesIO(data)).convert("RGB")
    text = _ocr_image(image, language, tesseract_cmd)
    return [PageText(1, text, True)] if text else []
