import os
from typing import Any

from pypdf import PdfReader


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Sliding-window character chunks."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks, start = [], 0
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += chunk_size - overlap
    return chunks


def load_folder(folder: str, chunk_size: int = 500, overlap: int = 50) -> list[dict[str, Any]]:
    """Loads .txt and .pdf files into chunks with source and page metadata."""
    chunks: list[dict[str, Any]] = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.lower().endswith(".pdf"):
            pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages)]
        elif name.lower().endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                pages = [(1, f.read())]
        else:
            continue
        for page, text in pages:
            for j, piece in enumerate(chunk_text(text, chunk_size, overlap)):
                chunks.append(
                    {
                        "chunk_id": f"{name}:p{page}:c{j}",
                        "source": name,
                        "page": page,
                        "text": piece,
                    }
                )
    return chunks
