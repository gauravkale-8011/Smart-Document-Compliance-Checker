import re
from typing import List, Dict, Any

from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """
    Split text into smaller overlapping chunks.

    Args:
        text: Input document text.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters.

    Returns:
        List of text chunks.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        # Try to end at a paragraph or sentence boundary
        if end < text_length:
            boundary = text.rfind("\n\n", start, end)

            if boundary == -1:
                boundary = text.rfind(". ", start, end)

            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = end - chunk_overlap

        # Ensure forward progress
        start = max(next_start, start + 1)

    return chunks


def detect_legal_section(text: str) -> str:
    """
    Detect a legal section or rule heading in a text chunk.

    This is a heuristic and should not be treated as
    authoritative legal metadata.
    """

    patterns = [
        r"(?im)^\s*Section\s+\d+[A-Za-z]?",
        r"(?im)^\s*Rule\s+\d+[A-Za-z]?",
        r"(?im)^\s*Article\s+\d+[A-Za-z]?",
        r"(?im)^\s*Regulation\s+\d+[A-Za-z]?"
    ]

    for pattern in patterns:

        match = re.search(pattern, text)

        if match:
            return match.group(0).strip()

    return "Not identified"


def chunk_document_pages(
    pages: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Convert extracted PDF pages into metadata-rich chunks.

    Args:
        pages: Extracted or cleaned page dictionaries.

    Returns:
        List of chunks with source and page metadata.
    """

    all_chunks = []

    chunk_counter = 1

    for page in pages:

        if "text" not in page:
            raise ValueError(
                "Each page must contain a text field."
            )

        page_text = page["text"]

        if not page_text.strip():
            continue

        text_chunks = split_into_chunks(page_text)

        for chunk_text in text_chunks:

            chunk_metadata = {
                "chunk_id": f"chunk_{chunk_counter}",
                "text": chunk_text,
                "source": page.get(
                    "source", "unknown"
                ),
                "page_number": page.get(
                    "page_number", None
                ),
                "section": detect_legal_section(
                    chunk_text
                ),
                "section_references": page.get(
                    "section_references", []
                )
            }

            all_chunks.append(chunk_metadata)

            chunk_counter += 1

    return all_chunks