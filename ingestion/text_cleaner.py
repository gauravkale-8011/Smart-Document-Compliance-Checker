import re
import unicodedata
from typing import List, Dict, Any


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving its meaning.

    Args:
        text: Raw text extracted from a PDF.

    Returns:
        Cleaned text.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        return ""

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove excessive spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the beginning and end of lines
    lines = [
        line.strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove spaces around newlines
    text = re.sub(r" *\n *", "\n", text)

    return text.strip()


def clean_extracted_pages(
    pages: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Clean text extracted from multiple PDF pages.

    Preserves source name and page number metadata.

    Args:
        pages: List of extracted PDF page dictionaries.

    Returns:
        Cleaned page dictionaries.
    """

    cleaned_pages = []

    for page in pages:

        if "text" not in page:
            raise ValueError(
                "Each page must contain a text field."
            )

        cleaned_page = page.copy()

        cleaned_page["text"] = clean_text(
            page["text"]
        )

        cleaned_pages.append(cleaned_page)

    return cleaned_pages


def normalize_for_search(text: str) -> str:
    """
    Normalize text for keyword-based searching.

    Original document text remains unchanged.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()