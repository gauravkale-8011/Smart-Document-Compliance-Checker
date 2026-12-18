import logging

from llm.gemini_client import GeminiClient

from llm.prompts import (
    build_clause_extraction_prompt,
    COMPLIANCE_SYSTEM_INSTRUCTION
)


logger = logging.getLogger(__name__)


class ClauseExtractor:
    """
    Extract important data protection clauses
    from agreements using Gemini.
    """

    def __init__(self, gemini_client=None):

        self.gemini = gemini_client or GeminiClient()

    def extract_clauses(
        self,
        agreement_text: str
    ) -> str:
        """
        Extract relevant clauses from agreement text.
        """

        if not isinstance(agreement_text, str):
            raise TypeError(
                "Agreement text must be a string."
            )

        if not agreement_text.strip():
            raise ValueError(
                "Agreement text cannot be empty."
            )

        # Build extraction prompt.
        prompt = build_clause_extraction_prompt(
            agreement_text=agreement_text
        )

        try:

            # Generate clause extraction response.
            response = self.gemini.generate_response(
                prompt=prompt,
                system_instruction=COMPLIANCE_SYSTEM_INSTRUCTION,
                temperature=0.1
            )

            if not isinstance(response, str) or not response.strip():
                raise RuntimeError(
                    "Gemini returned an empty clause extraction response."
                )

            return response.strip()

        except Exception:

            logger.exception(
                "Clause extraction failed."
            )

            raise