import json
import pytest

from unittest.mock import MagicMock, patch

from compliance.compliance_checker import ComplianceChecker
from compliance.citation_validator import CitationValidator
from compliance.report_generator import ReportGenerator

from llm.prompts import (
    build_compliance_prompt,
    build_clause_extraction_prompt,
    build_query_generation_prompt,
    build_question_answering_prompt
)


# ==================================================
# SAMPLE LEGAL DOCUMENTS
# ==================================================

@pytest.fixture
def sample_legal_documents():

    return [
        {
            "chunk_id": "chunk_1",
            "text": (
                "Section 8: Organisations must implement "
                "reasonable security safeguards."
            ),
            "source": "DPDP_Act.pdf",
            "page_number": 5,
            "section": "Section 8",
            "section_references": ["Section 8"]
        },
        {
            "chunk_id": "chunk_2",
            "text": (
                "Section 4: Personal data must be processed "
                "for a lawful purpose."
            ),
            "source": "DPDP_Act.pdf",
            "page_number": 7,
            "section": "Section 4",
            "section_references": ["Section 4"]
        }
    ]


# ==================================================
# CITATION VALIDATOR TESTS
# ==================================================

def test_extract_citations():

    validator = CitationValidator()

    text = """
    The organisation must comply with Section 8.
    Rule 6 also contains relevant requirements.
    Article 5 provides additional information.
    """

    citations = validator.extract_citations(text)

    assert "Section 8" in citations

    assert "Rule 6" in citations

    assert "Article 5" in citations


def test_extract_citations_empty():

    validator = CitationValidator()

    citations = validator.extract_citations("")

    assert citations == []


def test_extract_citations_invalid_input():

    validator = CitationValidator()

    with pytest.raises(TypeError):

        validator.extract_citations(123)


def test_validate_supported_citations(sample_legal_documents):

    validator = CitationValidator()

    analysis = (
        "The agreement addresses security safeguards "
        "under Section 8."
    )

    result = validator.validate_citations(
        analysis,
        sample_legal_documents
    )

    assert result["total_citations"] == 1

    assert result["supported_citations"] == ["Section 8"]

    assert result["unsupported_citations"] == []

    assert result["citation_support_percentage"] == 100.0


def test_validate_unsupported_citations(sample_legal_documents):

    validator = CitationValidator()

    analysis = "The agreement refers to Section 99."

    result = validator.validate_citations(
        analysis,
        sample_legal_documents
    )

    assert result["total_citations"] == 1

    assert result["unsupported_citations"] == ["Section 99"]

    assert result["citation_support_percentage"] == 0.0


def test_validate_no_citations(sample_legal_documents):

    validator = CitationValidator()

    analysis = "The agreement contains security safeguards."

    result = validator.validate_citations(
        analysis,
        sample_legal_documents
    )

    assert result["total_citations"] == 0

    assert result["validation_status"] == "No citations found"


def test_validate_citations_empty_documents():

    validator = CitationValidator()

    with pytest.raises(ValueError):

        validator.validate_citations(
            "The agreement follows Section 8.",
            []
        )


def test_validate_empty_analysis(sample_legal_documents):

    validator = CitationValidator()

    with pytest.raises(ValueError):

        validator.validate_citations(
            "",
            sample_legal_documents
        )


# ==================================================
# COMPLIANCE CHECKER TESTS
# ==================================================

def test_compliance_checker_empty_agreement():

    checker = ComplianceChecker.__new__(ComplianceChecker)

    with pytest.raises(ValueError):

        checker.check_compliance("")


def test_compliance_checker_invalid_input():

    checker = ComplianceChecker.__new__(ComplianceChecker)

    with pytest.raises(ValueError):

        checker.check_compliance(None)


def test_format_legal_context(sample_legal_documents):

    context = ComplianceChecker._format_legal_context(
        sample_legal_documents
    )

    assert "DPDP_Act.pdf" in context

    assert "Section 8" in context

    assert "Section 4" in context

    assert "security safeguards" in context


# ==================================================
# REPORT GENERATOR TESTS
# ==================================================

def test_generate_report(sample_legal_documents, tmp_path):

    generator = ReportGenerator()

    generator.output_directory = tmp_path

    compliance_result = {
        "analysis": "The agreement addresses Section 8.",
        "retrieved_documents": sample_legal_documents,
        "total_retrieved_documents": 2
    }

    citation_result = {
        "validation_status": "All citations are supported",
        "total_citations": 1,
        "supported_citations": ["Section 8"],
        "unsupported_citations": [],
        "citation_support_percentage": 100.0
    }

    report = generator.generate_report(
        compliance_result,
        citation_result
    )

    assert report["analysis"] == compliance_result["analysis"]

    assert report["total_retrieved_documents"] == 2

    assert report["retrieved_evidence"] == sample_legal_documents

    assert report["citation_validation"] == citation_result

    assert "report_id" in report

    assert "generated_at" in report

    assert "disclaimer" in report


def test_generate_report_without_citation_validation(
    sample_legal_documents,
    tmp_path
):

    generator = ReportGenerator()

    generator.output_directory = tmp_path

    compliance_result = {
        "analysis": "Compliance analysis completed.",
        "retrieved_documents": sample_legal_documents
    }

    report = generator.generate_report(compliance_result)

    assert report["citation_validation"]["validation_status"] == (
        "Not performed"
    )


def test_generate_report_invalid_input(tmp_path):

    generator = ReportGenerator()

    generator.output_directory = tmp_path

    with pytest.raises(TypeError):

        generator.generate_report("invalid")


def test_generate_report_missing_analysis(tmp_path):

    generator = ReportGenerator()

    generator.output_directory = tmp_path

    with pytest.raises(ValueError):

        generator.generate_report({})


def test_generate_markdown(sample_legal_documents, tmp_path):

    generator = ReportGenerator()

    generator.output_directory = tmp_path

    compliance_result = {
        "analysis": "The agreement addresses Section 8.",
        "retrieved_documents": sample_legal_documents
    }

    report = generator.generate_report(compliance_result)

    markdown = generator.generate_markdown(report)

    assert "# Smart Document Compliance Checker" in markdown

    assert "Compliance Analysis" in markdown

    assert "Retrieved Legal Evidence" in markdown

    assert "Section 8" in markdown

    assert "Disclaimer" in markdown


def test_save_reports(sample_legal_documents, tmp_path):

    generator = ReportGenerator()

    generator.output_directory = tmp_path

    compliance_result = {
        "analysis": "Compliance analysis completed.",
        "retrieved_documents": sample_legal_documents
    }

    report = generator.generate_report(compliance_result)

    paths = generator.save_report(report)

    assert "json_report" in paths

    assert "markdown_report" in paths

    assert paths["json_report"].endswith(".json")

    assert paths["markdown_report"].endswith(".md")

    assert tmp_path.exists()

    with open(
        paths["json_report"],
        "r",
        encoding="utf-8"
    ) as file:

        saved_report = json.load(file)

    assert saved_report["analysis"] == report["analysis"]

    assert saved_report["retrieved_evidence"] == sample_legal_documents


# ==================================================
# PROMPT GENERATION TESTS
# ==================================================

def test_build_compliance_prompt():

    prompt = build_compliance_prompt(
        agreement_text="Organisation collects personal data.",
        legal_context="Section 8 describes security safeguards."
    )

    assert "Organisation collects personal data." in prompt

    assert "Section 8" in prompt

    assert "Compliance Findings" in prompt


def test_build_clause_extraction_prompt():

    prompt = build_clause_extraction_prompt(
        "The organisation shall protect personal information."
    )

    assert "personal information" in prompt

    assert "Extract important clauses" in prompt


def test_build_query_generation_prompt():

    prompt = build_query_generation_prompt(
        "How should personal data be protected?"
    )

    assert "personal data" in prompt

    assert "search queries" in prompt.lower()


def test_build_question_answering_prompt():

    prompt = build_question_answering_prompt(
        user_query="What are security safeguards?",
        retrieved_context="Section 8 describes security safeguards."
    )

    assert "security safeguards" in prompt


def test_prompt_rejects_empty_agreement():

    with pytest.raises(ValueError):

        build_compliance_prompt(
            agreement_text="",
            legal_context="Section 8"
        )


def test_prompt_rejects_empty_legal_context():

    with pytest.raises(ValueError):

        build_compliance_prompt(
            agreement_text="Organisation collects personal data.",
            legal_context=""
        )


def test_clause_prompt_rejects_empty_input():

    with pytest.raises(ValueError):

        build_clause_extraction_prompt("")


def test_query_prompt_rejects_empty_input():

    with pytest.raises(ValueError):

        build_query_generation_prompt("")


def test_question_answering_prompt_rejects_empty_input():

    with pytest.raises(ValueError):

        build_question_answering_prompt(
            user_query="",
            retrieved_context="Section 8"
        )