import json
import uuid

from datetime import datetime, timezone
from typing import Dict, Any, Optional

from config import PROCESSED_DATA_DIR


class ReportGenerator:
    """
    Generate and save compliance analysis reports.

    Reports contain:
    1. Executive summary
    2. Compliance analysis
    3. Retrieved legal evidence
    4. Citation validation results
    5. Legal source coverage limitations
    6. Disclaimer
    """

    def __init__(self):

        self.output_directory = PROCESSED_DATA_DIR

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------
    # GENERATE REPORT
    # --------------------------------------------------

    def generate_report(
        self,
        compliance_result: Dict[str, Any],
        citation_validation: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Generate a structured compliance report.
        """

        if not isinstance(compliance_result, dict):

            raise TypeError(
                "Compliance result must be a dictionary."
            )

        if "analysis" not in compliance_result:

            raise ValueError(
                "Compliance result must contain an analysis field."
            )

        analysis = compliance_result["analysis"]

        if not isinstance(analysis, str) or not analysis.strip():

            raise ValueError(
                "Compliance analysis cannot be empty."
            )

        retrieved_documents = compliance_result.get(
            "retrieved_documents",
            []
        )

        if not isinstance(retrieved_documents, list):

            raise TypeError(
                "Retrieved documents must be a list."
            )

        if citation_validation is not None and not isinstance(
            citation_validation,
            dict
        ):

            raise TypeError(
                "Citation validation must be a dictionary."
            )

        # Generate a unique report ID.
        timestamp = datetime.now(timezone.utc)

        report_id = (
            "COMPLIANCE_"
            + timestamp.strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:8].upper()
        )

        # Default citation validation.
        citation_data = citation_validation or {
            "validation_status": "Not performed",
            "total_citations": 0,
            "supported_citations": [],
            "unsupported_citations": [],
            "citation_support_percentage": 0.0
        }

        # Legal source coverage limitation.
        coverage_note = (
            "The currently indexed legal sources include the "
            "Digital Personal Data Protection Act, 2023, and the "
            "Digital Personal Data Protection Rules, 2025 corrigendum. "
            "The complete DPDP Rules, 2025 text is not currently "
            "included in the indexed sources. Therefore, this report "
            "does not establish complete coverage of all applicable "
            "DPDP Rules. Findings should be reviewed against the "
            "complete and currently applicable legal text."
        )

        report = {

            "report_id": report_id,

            "generated_at": timestamp.isoformat(),

            "project_name": "Smart Document Compliance Checker",

            "frameworks": [
                "Digital Personal Data Protection Act, 2023",
                "Digital Personal Data Protection Rules, 2025 (corrigendum only)"
            ],

            "total_retrieved_documents": len(
                retrieved_documents
            ),

            "analysis": analysis,

            "retrieved_evidence": retrieved_documents,

            "citation_validation": citation_data,

            "legal_source_coverage": coverage_note,

            "disclaimer": (
                "This report is generated using an AI-assisted "
                "document analysis system. It is not legal advice "
                "or a final legal determination. All findings "
                "should be reviewed by a qualified legal professional."
            )
        }

        return report

    # --------------------------------------------------
    # VALIDATE REPORT
    # --------------------------------------------------

    @staticmethod
    def _validate_report(
        report: Dict[str, Any]
    ):
        """
        Validate report structure before saving or formatting.
        """

        if not isinstance(report, dict):

            raise TypeError(
                "Report must be a dictionary."
            )

        required_fields = [
            "report_id",
            "generated_at",
            "analysis",
            "retrieved_evidence",
            "citation_validation",
            "legal_source_coverage",
            "disclaimer"
        ]

        for field in required_fields:

            if field not in report:

                raise ValueError(
                    f"Report is missing required field: {field}"
                )

        if not isinstance(report["analysis"], str):

            raise TypeError(
                "Report analysis must be a string."
            )

        if not isinstance(report["retrieved_evidence"], list):

            raise TypeError(
                "Retrieved evidence must be a list."
            )

        if not isinstance(report["citation_validation"], dict):

            raise TypeError(
                "Citation validation must be a dictionary."
            )

        if not isinstance(report["legal_source_coverage"], str):

            raise TypeError(
                "Legal source coverage must be a string."
            )

    # --------------------------------------------------
    # GENERATE MARKDOWN
    # --------------------------------------------------

    def generate_markdown(
        self,
        report: Dict[str, Any]
    ) -> str:
        """
        Convert the report dictionary into readable Markdown.
        """

        self._validate_report(report)

        citation_data = report["citation_validation"]

        supported_citations = citation_data.get(
            "supported_citations",
            []
        )

        unsupported_citations = citation_data.get(
            "unsupported_citations",
            []
        )

        markdown = f"""
# Smart Document Compliance Checker

## Report Information

- Report ID: {report['report_id']}
- Generated At: {report['generated_at']}
- Frameworks: {', '.join(report.get('frameworks', []))}
- Retrieved Documents: {report.get('total_retrieved_documents', 0)}

---

## Compliance Analysis

{report['analysis']}

---

## Legal Source Coverage

{report['legal_source_coverage']}

---

## Retrieved Legal Evidence
"""

        for index, document in enumerate(
            report["retrieved_evidence"],
            start=1
        ):

            markdown += f"""

### Evidence {index}

- Source: {document.get('source', 'Unknown')}
- Page Number: {document.get('page_number', 'Unknown')}
- Section: {document.get('section', 'Not identified')}

**Content:**

{document.get('text', '')}

---
"""

        markdown += f"""

## Citation Validation

- Validation Status: {citation_data.get('validation_status', 'Not available')}
- Total Citations: {citation_data.get('total_citations', 0)}
- Supported Citations: {len(supported_citations)}
- Unsupported Citations: {len(unsupported_citations)}
- Citation Support Percentage: {citation_data.get('citation_support_percentage', 0.0)}%

### Supported Citations

"""

        for citation in supported_citations:

            markdown += f"- {citation}\n"

        markdown += "\n### Unsupported Citations\n\n"

        for citation in unsupported_citations:

            markdown += f"- {citation}\n"

        markdown += f"""

---

## Disclaimer

{report['disclaimer']}
"""

        return markdown.strip()

    # --------------------------------------------------
    # SAVE JSON REPORT
    # --------------------------------------------------

    def save_json_report(
        self,
        report: Dict[str, Any]
    ) -> str:
        """
        Save the report in JSON format.
        """

        self._validate_report(report)

        file_path = (
            self.output_directory
            / f"{report['report_id']}.json"
        )

        with open(
            file_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        return str(file_path)

    # --------------------------------------------------
    # SAVE MARKDOWN REPORT
    # --------------------------------------------------

    def save_markdown_report(
        self,
        report: Dict[str, Any]
    ) -> str:
        """
        Save the report in Markdown format.
        """

        self._validate_report(report)

        file_path = (
            self.output_directory
            / f"{report['report_id']}.md"
        )

        markdown_content = self.generate_markdown(
            report
        )

        with open(
            file_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(markdown_content)

        return str(file_path)

    # --------------------------------------------------
    # SAVE COMPLETE REPORT
    # --------------------------------------------------

    def save_report(
        self,
        report: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Save both JSON and Markdown versions.
        """

        json_path = self.save_json_report(
            report
        )

        markdown_path = self.save_markdown_report(
            report
        )

        return {
            "json_report": json_path,
            "markdown_report": markdown_path
        }