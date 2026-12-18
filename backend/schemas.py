from typing import List, Dict, Any, Optional

from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)


# ==================================================
# DOCUMENT UPLOAD SCHEMAS
# ==================================================

class DocumentUploadResponse(BaseModel):
    """Response returned after uploading an agreement."""

    success: bool

    message: str

    document_id: int = Field(gt=0)

    document_name: str = Field(min_length=1)

    file_size_bytes: int = Field(gt=0)


# ==================================================
# COMPLIANCE CHECK SCHEMAS
# ==================================================

class ComplianceCheckRequest(BaseModel):
    """Request to analyse an uploaded agreement."""

    model_config = ConfigDict(extra="forbid")

    document_id: int = Field(
        gt=0,
        description="ID of the uploaded agreement."
    )


class CitationValidationResponse(BaseModel):
    """Citation validation details."""

    validation_status: str

    total_citations: int = Field(ge=0)

    supported_citations: List[str] = Field(
        default_factory=list
    )

    unsupported_citations: List[str] = Field(
        default_factory=list
    )

    citation_support_percentage: float = Field(
        ge=0,
        le=100
    )

    validation_scope: Optional[str] = None


class ComplianceCheckResponse(BaseModel):
    """Response containing compliance analysis results."""

    success: bool

    report_id: str

    document_id: Optional[int] = None

    analysis: str

    total_retrieved_documents: int = Field(
        ge=0
    )

    retrieved_documents: List[Dict[str, Any]] = Field(
        default_factory=list
    )

    citation_validation: Optional[
        CitationValidationResponse
    ] = None


# ==================================================
# DOCUMENT INFORMATION SCHEMAS
# ==================================================

class DocumentResponse(BaseModel):
    """Information about an uploaded document."""

    id: int = Field(gt=0)

    document_name: str

    file_path: str

    file_size_bytes: Optional[int] = Field(
        default=None,
        ge=0
    )

    upload_date: Optional[str] = None


class DocumentListResponse(BaseModel):
    """Response containing uploaded documents."""

    total_documents: int = Field(ge=0)

    documents: List[DocumentResponse] = Field(
        default_factory=list
    )


# ==================================================
# REPORT SCHEMAS
# ==================================================

class ReportResponse(BaseModel):
    """Response containing a saved compliance report."""

    report_id: str

    document_id: Optional[int] = None

    analysis: str

    retrieved_documents: List[Dict[str, Any]] = Field(
        default_factory=list
    )

    citation_validation: Dict[str, Any] = Field(
        default_factory=dict
    )

    generated_at: Optional[str] = None


class ReportListItem(BaseModel):
    """Summary of a compliance report."""

    id: int = Field(gt=0)

    report_id: str

    document_id: Optional[int] = None

    analysis: str

    generated_at: Optional[str] = None


class ReportListResponse(BaseModel):
    """Response containing multiple reports."""

    total_reports: int = Field(ge=0)

    reports: List[ReportListItem] = Field(
        default_factory=list
    )