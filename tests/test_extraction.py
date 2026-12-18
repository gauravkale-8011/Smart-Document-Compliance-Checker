import pytest
import fitz

from ingestion.pdf_extractor import (
    extract_pdf_pages,
    extract_full_text
)

from ingestion.text_cleaner import (
    clean_text,
    clean_extracted_pages,
    normalize_for_search
)

from ingestion.metadata_extractor import (
    extract_document_metadata,
    extract_section_references,
    extract_page_metadata
)

from ingestion.document_chunker import (
    split_into_chunks,
    chunk_document_pages
)


# ==================================================
# PDF EXTRACTION TESTS
# ==================================================

def create_sample_pdf(file_path):

    document = fitz.open()

    page = document.new_page()

    page.insert_text(
        (72, 72),
        "Section 8: Security safeguards for personal data."
    )

    page.insert_text(
        (72, 110),
        "Organisations must protect personal information."
    )

    document.save(str(file_path))

    document.close()


def test_extract_pdf_pages(tmp_path):

    pdf_path = tmp_path / "sample.pdf"

    create_sample_pdf(pdf_path)

    pages = extract_pdf_pages(str(pdf_path))

    assert isinstance(pages, list)

    assert len(pages) == 1

    assert pages[0]["page_number"] == 1

    assert pages[0]["source"] == "sample.pdf"

    assert "Section 8" in pages[0]["text"]


def test_extract_full_text(tmp_path):

    pdf_path = tmp_path / "sample.pdf"

    create_sample_pdf(pdf_path)

    text = extract_full_text(str(pdf_path))

    assert isinstance(text, str)

    assert "Section 8" in text

    assert "personal information" in text


def test_extract_pdf_missing_file():

    with pytest.raises(FileNotFoundError):

        extract_pdf_pages("non_existing.pdf")


def test_extract_pdf_invalid_extension(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "This is not a PDF.",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        extract_pdf_pages(str(file_path))


def test_extract_empty_pdf(tmp_path):

    pdf_path = tmp_path / "empty.pdf"

    document = fitz.open()

    document.new_page()

    document.save(str(pdf_path))

    document.close()

    with pytest.raises(ValueError):

        extract_pdf_pages(str(pdf_path))


# ==================================================
# TEXT CLEANING TESTS
# ==================================================

def test_clean_text():

    text = "  Hello     World  \n\n\n Test  "

    cleaned = clean_text(text)

    assert cleaned == "Hello World\n\nTest"


def test_clean_text_empty():

    assert clean_text("") == ""


def test_clean_text_invalid_input():

    with pytest.raises(TypeError):

        clean_text(123)


def test_clean_extracted_pages():

    pages = [
        {
            "source": "sample.pdf",
            "page_number": 1,
            "text": "  Section 8   security safeguards  "
        }
    ]

    cleaned_pages = clean_extracted_pages(pages)

    assert len(cleaned_pages) == 1

    assert cleaned_pages[0]["text"] == (
        "Section 8 security safeguards"
    )


def test_normalize_for_search():

    text = "  SECTION 8: Security   Safeguards!  "

    normalized = normalize_for_search(text)

    assert isinstance(normalized, str)

    assert normalized == normalized.lower()

    assert "section 8" in normalized


# ==================================================
# METADATA EXTRACTION TESTS
# ==================================================

def test_extract_document_metadata(tmp_path):

    file_path = tmp_path / "agreement.pdf"

    file_path.write_bytes(b"sample PDF content")

    metadata = extract_document_metadata(str(file_path))

    assert metadata["document_name"] == "agreement.pdf"

    assert metadata["file_extension"] == ".pdf"

    assert metadata["file_size_bytes"] > 0

    assert metadata["file_size_kb"] > 0


def test_extract_section_references():

    text = """
    Section 8 describes security safeguards.
    Rule 6 describes additional requirements.
    """

    references = extract_section_references(text)

    assert any(
        reference.lower().startswith("section 8")
        for reference in references
    )

    assert any(
        reference.lower().startswith("rule 6")
        for reference in references
    )


def test_extract_page_metadata():

    pages = [
        {
            "source": "sample.pdf",
            "page_number": 1,
            "text": "Section 8: Security safeguards."
        }
    ]

    enriched_pages = extract_page_metadata(pages)

    assert len(enriched_pages) == 1

    assert "section_references" in enriched_pages[0]

    assert "character_count" in enriched_pages[0]

    assert enriched_pages[0]["character_count"] > 0


# ==================================================
# DOCUMENT CHUNKING TESTS
# ==================================================

def test_split_into_chunks():

    text = (
        "This is a sample legal document. "
        "It contains information about personal data. "
        "Organisations must protect personal information. "
    ) * 20

    chunks = split_into_chunks(
        text,
        chunk_size=100,
        chunk_overlap=20
    )

    assert isinstance(chunks, list)

    assert len(chunks) > 1

    assert all(
        isinstance(chunk, str)
        for chunk in chunks
    )

    assert all(
        len(chunk) <= 100
        for chunk in chunks
    )


def test_split_into_chunks_empty_text():

    chunks = split_into_chunks("")

    assert chunks == []


def test_split_into_chunks_invalid_size():

    with pytest.raises(ValueError):

        split_into_chunks(
            "Sample text",
            chunk_size=0
        )


def test_chunk_document_pages():

    pages = [
        {
            "source": "agreement.pdf",
            "page_number": 1,
            "text": (
                "Section 8: Security safeguards. "
                "Organisations must protect personal data. "
            ) * 20,
            "section_references": ["Section 8"]
        }
    ]

    chunks = chunk_document_pages(pages)

    assert isinstance(chunks, list)

    assert len(chunks) > 0

    for chunk in chunks:

        assert "chunk_id" in chunk

        assert "text" in chunk

        assert "source" in chunk

        assert "page_number" in chunk

        assert "section" in chunk

        assert "section_references" in chunk

        assert chunk["source"] == "agreement.pdf"

        assert chunk["page_number"] == 1

        assert isinstance(chunk["text"], str)

        assert len(chunk["text"]) > 0