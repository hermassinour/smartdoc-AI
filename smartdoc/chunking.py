"""Simple paragraph-aware text chunking, with overlap."""
from dataclasses import dataclass
from .extraction import PageText


@dataclass
class TextChunk:
    page: int
    text: str


def chunk_pages(pages: list[PageText], chunk_size: int = 900, overlap: int = 150) -> list[TextChunk]:
    if not (chunk_size > overlap >= 0):
        raise ValueError("chunk_size must be greater than overlap >= 0")
    chunks: list[TextChunk] = []
    for page in pages:
        text = " ".join(page.text.split())
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                break_at = text.rfind(" ", start + chunk_size // 2, end)
                if break_at > start:
                    end = break_at
            section = text[start:end].strip()
            if section:
                chunks.append(TextChunk(page.page, section))
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks
