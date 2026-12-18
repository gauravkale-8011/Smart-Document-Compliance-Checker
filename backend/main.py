import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.routes import router

from database.db_connection import (
    initialize_database,
    check_database_connection
)

from database.models import DatabaseModels

from config import (
    APP_NAME,
    APP_VERSION
)


# ==================================================
# LOGGING CONFIGURATION
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ==================================================
# APPLICATION LIFESPAN
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    try:

        logger.info("Initializing application...")

        # Initialize database.
        initialize_database()

        # Create required database tables.
        DatabaseModels.create_tables()

        # Verify database connection.
        if not check_database_connection():
            raise RuntimeError("Database connection failed.")

        logger.info(
            "%s started successfully.",
            APP_NAME
        )

        yield

    except Exception:

        logger.exception(
            "Application startup or runtime failed."
        )

        raise

    finally:

        logger.info(
            "%s shutting down.",
            APP_NAME
        )


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "An Advanced RAG-based application for "
        "analysing agreements against India's "
        "Digital Personal Data Protection Act, 2023 "
        "and Digital Personal Data Protection Rules, 2025."
    ),
    lifespan=lifespan
)


# ==================================================
# REGISTER ROUTES
# ==================================================

app.include_router(
    router,
    prefix="/api",
    tags=["Document Compliance"]
)


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/")
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "message": "Smart Document Compliance Checker API is running.",
        "documentation": "/docs"
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
def health_check():

    database_healthy = check_database_connection()

    return {
        "status": (
            "healthy"
            if database_healthy
            else "unhealthy"
        ),
        "database": (
            "connected"
            if database_healthy
            else "disconnected"
        ),
        "application": APP_NAME,
        "version": APP_VERSION
    }