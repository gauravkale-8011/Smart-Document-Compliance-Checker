import re
from pathlib import Path
from typing import Dict, List, Any


def extract_document_metadata(
    file_path: str
) -> Dict[str, Any]:
    """
    Extract basic metadata from a document.

    Args:
        file_path: Path of the document.

    Returns:
        Dictionary containing document metadata.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    return {
        "document_name": path.name,
        "file_extension": path.suffix.lower(),
        "file_size_bytes": path.stat().st_size,
        "file_size_kb": round(
            path.stat().st_size / 1024, 2
        ),
    }


def extract_section_references(
    text: str
) -> List[str]:
    """
    Identify section, rule and article references
    in extracted legal document text.

    Args:
        text: Extracted document text.

    Returns:
        List of unique references.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    patterns = [
        r"\bSection\s+\d+[A-Za-z]?(?:\([^)]+\))*",
        r"\bRule\s+\d+[A-Za-z]?(?:\([^)]+\))*",
        r"\bArticle\s+\d+[A-Za-z]?(?:\([^)]+\))*",
        r"\bRegulation\s+\d+[A-Za-z]?(?:\([^)]+\))*",
    ]

    references = []

    for pattern in patterns:

        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        references.extend(matches)

    # Remove duplicate references while preserving order
    unique_references = list(
        dict.fromkeys(
            reference.strip()
            for reference in references
        )
    )

    return unique_references


def extract_page_metadata(
    pages: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Add legal reference metadata to extracted PDF pages.

    Args:
        pages: List of page dictionaries returned
               by the PDF extractor.

    Returns:
        Pages containing additional metadata.
    """

    enriched_pages = []

    for page in pages:

        if "text" not in page:
            raise ValueError(
                "Page must contain extracted text."
            )

        enriched_page = page.copy()

        text = page["text"]

        enriched_page["section_references"] = (
            extract_section_references(text)
        )

        enriched_page["character_count"] = len(text)

        enriched_pages.append(enriched_page)

    return enriched_pages