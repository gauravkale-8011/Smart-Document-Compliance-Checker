import logging
import fitz
import pytesseract

from pathlib import Path
from typing import List, Dict, Union

from PIL import Image


logger = logging.getLogger(__name__)


# ==================================================
# TESSERACT CONFIGURATION
# ==================================================

TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(
        TESSERACT_PATH
    )


# ==================================================
# OCR EXTRACTION
# ==================================================

def extract_text_using_ocr(page) -> str:
    """
    Extract text from a scanned PDF page using Tesseract OCR.
    """

    try:

        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(300 / 72, 300 / 72),
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pixmap.width, pixmap.height],
            pixmap.samples
        )

        text = pytesseract.image_to_string(
            image,
            lang="eng",
            config="--psm 3"
        )

        return text.strip()

    except pytesseract.TesseractNotFoundError as error:

        raise RuntimeError(
            "Tesseract OCR executable was not found. "
            "Check its installation path."
        ) from error

    except Exception as error:

        raise RuntimeError(
            f"OCR extraction failed: {error}"
        ) from error


# ==================================================
# PDF PAGE EXTRACTION
# ==================================================

def extract_pdf_pages(
    pdf_path: Union[str, Path]
) -> List[Dict]:

    """
    Extract text from every page of a PDF.

    Uses PyMuPDF for normal PDFs and Tesseract OCR
    for scanned or image-based pages.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":

        raise ValueError(
            "Only PDF files are supported."
        )

    extracted_pages = []

    try:

        with fitz.open(pdf_path) as document:

            if document.is_encrypted:

                raise ValueError(
                    "The PDF is password protected."
                )

            if len(document) == 0:

                raise ValueError(
                    "The PDF does not contain any pages."
                )

            for page_index, page in enumerate(document):

                # First try normal text extraction.
                text = page.get_text("text").strip()

                extraction_method = "text"

                # Use OCR if the page has little or no text.
                if len(text) < 30:

                    logger.info(
                        "Using OCR for %s, page %s",
                        pdf_path.name,
                        page_index + 1
                    )

                    text = extract_text_using_ocr(page)

                    extraction_method = "ocr"

                if not text.strip():

                    logger.warning(
                        "No text extracted from %s, page %s",
                        pdf_path.name,
                        page_index + 1
                    )

                extracted_pages.append({

                    "source": pdf_path.name,

                    "page_number": page_index + 1,

                    "text": text,

                    "extraction_method": extraction_method

                })

    except (FileNotFoundError, ValueError, RuntimeError):
        raise

    except Exception as error:

        raise RuntimeError(
            f"Error extracting PDF {pdf_path.name}: {error}"
        ) from error

    total_text = "".join(
        page["text"]
        for page in extracted_pages
    )

    if not total_text.strip():

        raise ValueError(
            "No readable text found, even after OCR processing."
        )

    return extracted_pages


# ==================================================
# FULL DOCUMENT EXTRACTION
# ==================================================

def extract_full_text(
    pdf_path: Union[str, Path]
) -> str:

    """
    Extract and combine text from all PDF pages.
    """

    pages = extract_pdf_pages(pdf_path)

    full_text = "\n\n".join(
        page["text"]
        for page in pages
    )

    return full_text