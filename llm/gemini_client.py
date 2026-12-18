import logging
import time
import random

from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL
)


logger = logging.getLogger(__name__)


class GeminiClient:
    """
    Client for communicating with Google's Gemini API.
    Includes retry handling for temporary API failures.
    """

    def __init__(self):

        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is missing. "
                "Add your API key to the project's .env file."
            )

        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        self.model_name = GEMINI_MODEL

        self.max_retries = 3
        self.initial_delay = 2

        logger.info(
            "Gemini client initialized: %s",
            self.model_name
        )

    def _is_retryable_error(self, error):
        """
        Identify temporary API errors that can be retried.
        """

        status_code = getattr(
            error,
            "code",
            getattr(error, "status_code", None)
        )

        if status_code in (429, 500, 502, 503, 504):
            return True

        error_message = str(error).lower()

        retryable_messages = [
            "unavailable",
            "high demand",
            "rate limit",
            "resource exhausted",
            "temporarily unavailable",
            "connection reset",
            "connection timeout",
            "timed out"
        ]

        return any(
            message in error_message
            for message in retryable_messages
        )

    def generate_response(
        self,
        prompt: str,
        system_instruction: str = None,
        temperature: float = 0.2
    ) -> str:

        """
        Generate a text response using Gemini.
        Retries temporary API failures with exponential backoff.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Prompt cannot be empty."
            )

        if not isinstance(temperature, (int, float)):
            raise TypeError(
                "Temperature must be a numeric value."
            )

        if not 0 <= temperature <= 2:
            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        if system_instruction is not None:
            if not isinstance(system_instruction, str):
                raise TypeError(
                    "System instruction must be a string."
                )

        config = types.GenerateContentConfig(
            temperature=float(temperature),
            system_instruction=system_instruction
        )

        for attempt in range(1, self.max_retries + 1):

            try:

                logger.info(
                    "Gemini request attempt %s/%s",
                    attempt,
                    self.max_retries
                )

                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt.strip(),
                    config=config
                )

                response_text = response.text

                if not response_text or not response_text.strip():
                    raise RuntimeError(
                        "Gemini returned an empty response."
                    )

                logger.info(
                    "Gemini response generated successfully."
                )

                return response_text.strip()

            except Exception as error:

                if (
                    self._is_retryable_error(error)
                    and attempt < self.max_retries
                ):

                    delay = (
                        self.initial_delay * (2 ** (attempt - 1))
                    )

                    delay += random.uniform(0, 1)

                    logger.warning(
                        "Temporary Gemini API error: %s. "
                        "Retrying in %.2f seconds.",
                        error,
                        delay
                    )

                    time.sleep(delay)

                else:

                    logger.exception(
                        "Gemini API request failed after attempt %s.",
                        attempt
                    )

                    raise