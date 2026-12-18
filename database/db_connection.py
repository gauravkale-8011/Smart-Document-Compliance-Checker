import logging
import sqlite3

from contextlib import contextmanager

from config import BASE_DIR


logger = logging.getLogger(__name__)


# ==================================================
# DATABASE CONFIGURATION
# ==================================================

DATABASE_DIR = BASE_DIR / "data"

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATABASE_PATH = DATABASE_DIR / "compliance_checker.db"


# ==================================================
# DATABASE CONNECTION
# ==================================================

def get_connection():
    """
    Create and return a SQLite database connection.
    """

    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    # Enable foreign key constraints.
    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    return connection


# ==================================================
# DATABASE CONNECTION CONTEXT MANAGER
# ==================================================

@contextmanager
def database_connection():
    """
    Manage database connections automatically.

    Commits successful operations and rolls back
    failed operations.
    """

    connection = get_connection()

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


# ==================================================
# INITIALIZE DATABASE
# ==================================================

def initialize_database():
    """
    Initialize the SQLite database.
    """

    try:

        with database_connection() as connection:

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

        logger.info(
            "Database initialized successfully at %s",
            DATABASE_PATH
        )

    except sqlite3.Error:

        logger.exception(
            "Database initialization failed."
        )

        raise


# ==================================================
# CHECK DATABASE CONNECTION
# ==================================================

def check_database_connection() -> bool:
    """
    Check whether the database connection is working.
    """

    try:

        with database_connection() as connection:

            connection.execute("SELECT 1")

        return True

    except sqlite3.Error:

        logger.exception(
            "Database connection check failed."
        )

        return False