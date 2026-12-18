import json
import logging

from typing import Dict, Any, List, Optional

from database.db_connection import database_connection


logger = logging.getLogger(__name__)


class DatabaseModels:
    """
    Manage database tables and database operations
    for the Smart Document Compliance Checker.
    """

    # ==================================================
    # CREATE DATABASE TABLES
    # ==================================================

    @staticmethod
    def create_tables():

        with database_connection() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    document_name TEXT NOT NULL,

                    file_path TEXT NOT NULL,

                    file_size_bytes INTEGER,

                    upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP

                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS compliance_reports (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    report_id TEXT UNIQUE NOT NULL,

                    document_id INTEGER,

                    analysis TEXT NOT NULL,

                    retrieved_documents TEXT,

                    citation_validation TEXT,

                    report_data TEXT,

                    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE SET NULL

                )
            """)

        logger.info("Database tables created successfully.")

    # ==================================================
    # SAVE DOCUMENT
    # ==================================================

    @staticmethod
    def save_document(
        document_name: str,
        file_path: str,
        file_size_bytes: Optional[int] = None
    ) -> int:

        if not isinstance(document_name, str) or not document_name.strip():
            raise ValueError("Document name cannot be empty.")

        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("File path cannot be empty.")

        if file_size_bytes is not None:
            if not isinstance(file_size_bytes, int) or file_size_bytes < 0:
                raise ValueError("File size must be a non-negative integer.")

        with database_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO documents (
                    document_name,
                    file_path,
                    file_size_bytes
                )
                VALUES (?, ?, ?)
                """,
                (
                    document_name.strip(),
                    file_path,
                    file_size_bytes
                )
            )

            return cursor.lastrowid

    # ==================================================
    # GET DOCUMENT
    # ==================================================

    @staticmethod
    def get_document(
        document_id: int
    ) -> Optional[Dict[str, Any]]:

        with database_connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE id = ?
                """,
                (document_id,)
            ).fetchone()

            return dict(row) if row else None

    # ==================================================
    # GET ALL DOCUMENTS
    # ==================================================

    @staticmethod
    def get_all_documents() -> List[Dict[str, Any]]:

        with database_connection() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM documents
                ORDER BY upload_date DESC
                """
            ).fetchall()

            return [
                dict(row)
                for row in rows
            ]

    # ==================================================
    # SAVE COMPLIANCE REPORT
    # ==================================================

    @staticmethod
    def save_compliance_report(
        report: Dict[str, Any],
        document_id: Optional[int] = None
    ) -> int:

        if not isinstance(report, dict):
            raise TypeError("Report must be a dictionary.")

        required_fields = [
            "report_id",
            "analysis"
        ]

        for field in required_fields:

            if not report.get(field):
                raise ValueError(
                    f"Report is missing required field: {field}"
                )

        retrieved_documents = json.dumps(
            report.get("retrieved_evidence", []),
            ensure_ascii=False,
            default=str
        )

        citation_validation = json.dumps(
            report.get("citation_validation", {}),
            ensure_ascii=False,
            default=str
        )

        report_data = json.dumps(
            report,
            ensure_ascii=False,
            default=str
        )

        with database_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO compliance_reports (
                    report_id,
                    document_id,
                    analysis,
                    retrieved_documents,
                    citation_validation,
                    report_data
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    report["report_id"],
                    document_id,
                    report["analysis"],
                    retrieved_documents,
                    citation_validation,
                    report_data
                )
            )

            return cursor.lastrowid

    # ==================================================
    # GET COMPLIANCE REPORT
    # ==================================================

    @staticmethod
    def get_compliance_report(
        report_id: str
    ) -> Optional[Dict[str, Any]]:

        with database_connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM compliance_reports
                WHERE report_id = ?
                """,
                (report_id,)
            ).fetchone()

            if row is None:
                return None

            result = dict(row)

            result["retrieved_documents"] = json.loads(
                result["retrieved_documents"] or "[]"
            )

            result["citation_validation"] = json.loads(
                result["citation_validation"] or "{}"
            )

            result["report_data"] = json.loads(
                result["report_data"] or "{}"
            )

            return result

    # ==================================================
    # GET ALL COMPLIANCE REPORTS
    # ==================================================

    @staticmethod
    def get_all_compliance_reports() -> List[Dict[str, Any]]:

        with database_connection() as connection:

            rows = connection.execute(
                """
                SELECT
                    id,
                    report_id,
                    document_id,
                    analysis,
                    generated_at
                FROM compliance_reports
                ORDER BY generated_at DESC
                """
            ).fetchall()

            return [
                dict(row)
                for row in rows
            ]