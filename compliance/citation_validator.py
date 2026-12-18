import re

from typing import List, Dict, Any, Set


class CitationValidator:
    """
    Validate whether statutory references in an AI-generated
    compliance analysis appear in retrieved legal evidence.

    IMPORTANT:
    This validator checks reference presence, not semantic
    correctness or whether the evidence legally supports
    the conclusion.
    """

    # --------------------------------------------------
    # CITATION PATTERNS
    # --------------------------------------------------

    CITATION_PATTERN = re.compile(
        r"\b(Section|Rule|Article|Regulation)\s+"
        r"(\d+[A-Za-z]?)"
        r"((?:\s*\(\s*[A-Za-z0-9]+\s*\))*)",
        re.IGNORECASE
    )

    # --------------------------------------------------
    # NORMALIZE CITATIONS
    # --------------------------------------------------

    @staticmethod
    def normalize_citation(citation: str) -> str:

        if not isinstance(citation, str):
            return ""

        citation = citation.lower().strip()

        citation = re.sub(r"\s+", "", citation)

        citation = re.sub(
            r"\(([^)]+)\)",
            lambda match: f"({match.group(1).lower()})",
            citation
        )

        return citation

    # --------------------------------------------------
    # EXTRACT CITATIONS
    # --------------------------------------------------

    def extract_citations(self, text: str) -> List[str]:

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        citations = []

        for match in self.CITATION_PATTERN.finditer(text):

            citation = self.normalize_citation(
                match.group(0)
            )

            if citation:
                citations.append(citation)

        return list(dict.fromkeys(citations))

    # --------------------------------------------------
    # IDENTIFY AGREEMENT REFERENCES
    # --------------------------------------------------

    @staticmethod
    def _is_agreement_reference(
        text: str,
        start: int
    ) -> bool:
        """
        Avoid treating explicitly labelled agreement clauses
        as statutory references.
        """

        preceding_text = text[max(0, start - 150):start]

        agreement_patterns = [

            r"agreement\s+clause\s*[:\-]?\s*$",

            r"agreement\s+section\s*[:\-]?\s*$",

            r"contract\s+clause\s*[:\-]?\s*$",

            r"agreement\s+page\s*[:\-]?\s*$",

            r"contract\s+section\s*[:\-]?\s*$",

            r"clause\s+reference\s*[:\-]?\s*$"
        ]

        return any(
            re.search(
                pattern,
                preceding_text,
                flags=re.IGNORECASE
            )
            for pattern in agreement_patterns
        )

    # --------------------------------------------------
    # EXTRACT LEGAL CITATIONS
    # --------------------------------------------------

    def extract_legal_citations(
        self,
        text: str
    ) -> List[str]:

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        citations = []

        for match in self.CITATION_PATTERN.finditer(text):

            if self._is_agreement_reference(
                text,
                match.start()
            ):
                continue

            citation = self.normalize_citation(
                match.group(0)
            )

            if citation:
                citations.append(citation)

        return list(dict.fromkeys(citations))

    # --------------------------------------------------
    # COLLECT SUPPORTED REFERENCES
    # --------------------------------------------------

    def _collect_supported_references(
        self,
        retrieved_documents: List[Dict[str, Any]]
    ) -> Set[str]:

        supported_references = set()

        for document in retrieved_documents:

            if not isinstance(document, dict):
                continue

            # References extracted during ingestion.
            section_references = document.get(
                "section_references",
                []
            )

            if isinstance(section_references, list):

                for reference in section_references:

                    if not isinstance(reference, str):
                        continue

                    extracted = self.extract_legal_citations(
                        reference
                    )

                    supported_references.update(extracted)

            # Section metadata.
            section = document.get("section")

            if isinstance(section, str):

                extracted = self.extract_legal_citations(
                    section
                )

                supported_references.update(extracted)

            # References present in retrieved legal text.
            document_text = document.get("text", "")

            if isinstance(document_text, str):

                document_citations = self.extract_legal_citations(
                    document_text
                )

                supported_references.update(
                    document_citations
                )

        return supported_references

    # --------------------------------------------------
    # VALIDATE CITATIONS
    # --------------------------------------------------

    def validate_citations(
        self,
        analysis: str,
        retrieved_documents: List[Dict[str, Any]]
    ) -> Dict[str, Any]:

        if not isinstance(analysis, str) or not analysis.strip():

            raise ValueError(
                "Analysis cannot be empty."
            )

        if not isinstance(retrieved_documents, list):

            raise TypeError(
                "Retrieved documents must be a list."
            )

        # Extract statutory references.
        analysis_citations = self.extract_legal_citations(
            analysis
        )

        # Collect references from retrieved evidence.
        supported_references = self._collect_supported_references(
            retrieved_documents
        )

        supported_citations = []
        unsupported_citations = []

        for citation in analysis_citations:

            normalized = self.normalize_citation(
                citation
            )

            if normalized in supported_references:

                supported_citations.append(citation)

            else:

                unsupported_citations.append(citation)

        # Calculate citation support percentage.
        total_citations = len(analysis_citations)

        if total_citations == 0:

            validation_status = "No citations found"

            citation_support_percentage = 0.0

        else:

            citation_support_percentage = round(
                (
                    len(supported_citations)
                    / total_citations
                ) * 100,
                2
            )

            if unsupported_citations:

                validation_status = (
                    "Some citations are unsupported"
                )

            else:

                validation_status = (
                    "All citations are present in retrieved evidence"
                )

        return {

            "validation_status": validation_status,

            "total_citations": total_citations,

            "supported_citations": supported_citations,

            "unsupported_citations": unsupported_citations,

            "citation_support_percentage": (
                citation_support_percentage
            ),

            "validation_scope": (
                "Reference presence only. "
                "Semantic legal support and legal correctness "
                "require separate verification."
            )
        }