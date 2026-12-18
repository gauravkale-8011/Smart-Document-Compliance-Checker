import logging
import uuid

from pathlib import Path

import fitz

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from ingestion.pdf_extractor import extract_full_text
from ingestion.ingestion_pipeline import LegalDocumentIngestion

from compliance.compliance_checker import ComplianceChecker
from compliance.citation_validator import CitationValidator
from compliance.report_generator import ReportGenerator

from database.models import DatabaseModels

from config import (
    AGREEMENT_DIR,
    RULEBOOK_DIR,
    MAX_FILE_SIZE_MB
)

from backend.schemas import (
    DocumentUploadResponse,
    ComplianceCheckRequest,
    ComplianceCheckResponse,
    DocumentListResponse,
    ReportResponse,
    ReportListResponse,
    ReportListItem
)


# ==================================================
# LOGGING CONFIGURATION
# ==================================================

logger = logging.getLogger(__name__)

router = APIRouter()


# ==================================================
# COMPONENT INITIALIZATION
# ==================================================

compliance_checker = None

citation_validator = CitationValidator()

report_generator = ReportGenerator()


def get_compliance_checker():
    """
    Initialize the compliance checker only when required.
    """

    global compliance_checker

    if compliance_checker is None:

        logger.info("Initializing ComplianceChecker.")

        compliance_checker = ComplianceChecker()

    return compliance_checker


# ==================================================
# PDF VALIDATION
# ==================================================

def validate_pdf(file_path: Path):
    """
    Verify that an uploaded file is a valid PDF.
    """

    try:

        with fitz.open(str(file_path)) as document:

            if not document.is_pdf:
                raise ValueError("Invalid PDF file.")

            if document.page_count == 0:
                raise ValueError("PDF contains no pages.")

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid or readable PDF."
        ) from error


# ==================================================
# INGEST LEGAL DOCUMENTS
# ==================================================

@router.post("/legal-documents/ingest")
def ingest_legal_documents():
    """
    Process legal PDFs stored in the rulebooks directory
    and build FAISS and BM25 indexes.
    """

    global compliance_checker

    try:

        if not RULEBOOK_DIR.exists():

            raise HTTPException(
                status_code=404,
                detail="Legal rulebook directory not found."
            )

        pdf_files = sorted(
            [
                path
                for path in RULEBOOK_DIR.iterdir()
                if path.is_file()
                and path.suffix.lower() == ".pdf"
            ]
        )

        if not pdf_files:

            raise HTTPException(
                status_code=404,
                detail="No legal PDF documents found."
            )

        logger.info(
            "Starting ingestion of %s legal documents.",
            len(pdf_files)
        )

        ingestion_pipeline = LegalDocumentIngestion()

        result = ingestion_pipeline.ingest(pdf_files)

        # Reset checker to use newly generated indexes.
        compliance_checker = None

        logger.info("Legal document ingestion completed.")

        return result

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Legal document ingestion failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Legal document ingestion failed."
        )


# ==================================================
# UPLOAD AGREEMENT PDF
# ==================================================

@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse
)
async def upload_document(
    file: UploadFile = File(...)
):
    """
    Upload, validate and save an agreement PDF.
    """

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    # Sanitize filename across operating systems.
    original_filename = Path(
        file.filename.replace("\\", "/")
    ).name

    if not original_filename:

        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    if Path(original_filename).suffix.lower() != ".pdf":

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    max_size = MAX_FILE_SIZE_MB * 1024 * 1024

    file_size = 0

    unique_filename = (
        f"{uuid.uuid4().hex}_{original_filename}"
    )

    file_path = AGREEMENT_DIR / unique_filename

    try:

        AGREEMENT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Read and save the file in controlled chunks.
        with open(file_path, "wb") as destination:

            while True:

                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                file_size += len(chunk)

                if file_size > max_size:

                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"File size exceeds "
                            f"{MAX_FILE_SIZE_MB} MB."
                        )
                    )

                destination.write(chunk)

        if file_size == 0:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Verify actual PDF structure.
        validate_pdf(file_path)

        # Store document metadata in SQLite.
        document_id = DatabaseModels.save_document(
            document_name=original_filename,
            file_path=str(file_path),
            file_size_bytes=file_size
        )

        logger.info(
            "Document uploaded successfully. ID: %s",
            document_id
        )

        return DocumentUploadResponse(
            success=True,
            message="Document uploaded successfully.",
            document_id=document_id,
            document_name=original_filename,
            file_size_bytes=file_size
        )

    except HTTPException:

        if file_path.exists():
            file_path.unlink()

        raise

    except Exception:

        if file_path.exists():
            file_path.unlink()

        logger.exception(
            "Agreement upload failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Document upload failed."
        )

    finally:

        await file.close()


# ==================================================
# GET ALL UPLOADED DOCUMENTS
# ==================================================

@router.get(
    "/documents",
    response_model=DocumentListResponse
)
def get_documents():
    """
    Retrieve all uploaded agreements.
    """

    try:

        documents = DatabaseModels.get_all_documents()

        return DocumentListResponse(
            total_documents=len(documents),
            documents=documents
        )

    except Exception:

        logger.exception(
            "Failed to retrieve uploaded documents."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve documents."
        )


# ==================================================
# RUN COMPLIANCE CHECK
# ==================================================

@router.post(
    "/compliance/check",
    response_model=ComplianceCheckResponse
)
def check_document_compliance(
    request: ComplianceCheckRequest
):
    """
    Analyse an uploaded agreement against
    the indexed legal documents.
    """

    document = DatabaseModels.get_document(
        request.document_id
    )

    if document is None:

        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    file_path = Path(
        document["file_path"]
    )

    if not file_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Uploaded PDF file not found."
        )

    try:

        # Step 1: Extract agreement text.
        agreement_text = extract_full_text(
            str(file_path)
        )

        if not agreement_text or not agreement_text.strip():

            raise HTTPException(
                status_code=400,
                detail="The uploaded agreement contains no extractable text."
            )

        # Step 2: Run Advanced RAG compliance analysis.
        checker = get_compliance_checker()

        compliance_result = checker.check_compliance(
            agreement_text
        )

        # Step 3: Validate citations.
        citation_result = citation_validator.validate_citations(
            analysis=compliance_result["analysis"],
            retrieved_documents=compliance_result[
                "retrieved_documents"
            ]
        )

        # Step 4: Generate report.
        report = report_generator.generate_report(
            compliance_result=compliance_result,
            citation_validation=citation_result
        )

        # Step 5: Save JSON and Markdown reports.
        report_paths = report_generator.save_report(
            report
        )

        logger.info(
            "Reports saved: %s",
            report_paths
        )

        # Step 6: Store report in SQLite.
        DatabaseModels.save_compliance_report(
            report=report,
            document_id=request.document_id
        )

        logger.info(
            "Compliance report generated successfully. "
            "Report ID: %s",
            report["report_id"]
        )

        # Step 7: Return compliance results.
        return ComplianceCheckResponse(
            success=True,
            report_id=report["report_id"],
            document_id=request.document_id,
            analysis=report["analysis"],
            total_retrieved_documents=report[
                "total_retrieved_documents"
            ],
            citation_validation=citation_result
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Compliance analysis failed for document ID %s.",
            request.document_id
        )

        raise HTTPException(
            status_code=500,
            detail="Compliance analysis failed. Check server logs."
        )


# ==================================================
# GET COMPLIANCE REPORT
# ==================================================

@router.get(
    "/reports/{report_id}",
    response_model=ReportResponse
)
def get_compliance_report(
    report_id: str
):
    """
    Retrieve a previously generated compliance report.
    """

    report = DatabaseModels.get_compliance_report(
        report_id
    )

    if report is None:

        raise HTTPException(
            status_code=404,
            detail="Compliance report not found."
        )

    return ReportResponse(
        report_id=report["report_id"],
        document_id=report["document_id"],
        analysis=report["analysis"],
        retrieved_documents=report["retrieved_documents"],
        citation_validation=report["citation_validation"],
        generated_at=report["generated_at"]
    )


# ==================================================
# GET ALL COMPLIANCE REPORTS
# ==================================================

@router.get(
    "/reports",
    response_model=ReportListResponse
)
def get_all_reports():
    """
    Retrieve summaries of all compliance reports.
    """

    reports = DatabaseModels.get_all_compliance_reports()

    return ReportListResponse(
        total_reports=len(reports),
        reports=[
            ReportListItem(**report)
            for report in reports
        ]
    )