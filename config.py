import os
from pathlib import Path
from dotenv import load_dotenv

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
DATA_DIR = BASE_DIR / "data"

RULEBOOK_DIR = DATASET_DIR / "rulebooks"
AGREEMENT_DIR = DATASET_DIR / "agreements"
TEST_DOCUMENT_DIR = DATASET_DIR / "test_documents"

PROCESSED_DATA_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

FAISS_INDEX_DIR = VECTOR_STORE_DIR / "faiss_index"
BM25_INDEX_DIR = VECTOR_STORE_DIR / "bm25_index"


# --------------------------------------------------
# CREATE REQUIRED DIRECTORIES
# --------------------------------------------------

DIRECTORIES = [
    RULEBOOK_DIR,
    AGREEMENT_DIR,
    TEST_DOCUMENT_DIR,
    PROCESSED_DATA_DIR,
    FAISS_INDEX_DIR,
    BM25_INDEX_DIR,
]

for directory in DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY is missing. Check your .env file.")


# --------------------------------------------------
# GEMINI CONFIGURATION
# --------------------------------------------------

GEMINI_MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# EMBEDDING MODEL CONFIGURATION
# --------------------------------------------------

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

EMBEDDING_DIMENSION = 384


# --------------------------------------------------
# RERANKER CONFIGURATION
# --------------------------------------------------

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------
# RETRIEVAL CONFIGURATION
# --------------------------------------------------

VECTOR_TOP_K = 10

BM25_TOP_K = 10

RRF_K = 60

FINAL_TOP_K = 5

RERANKER_TOP_K = 5


# --------------------------------------------------
# DOCUMENT CHUNKING CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 800

CHUNK_OVERLAP = 150


# --------------------------------------------------
# SUPPORTED DOCUMENTS
# --------------------------------------------------

SUPPORTED_FILE_TYPES = [".pdf"]


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

API_HOST = "127.0.0.1"

API_PORT = 8000


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

APP_NAME = "Smart Document Compliance Checker"

APP_VERSION = "1.0.0"

MAX_FILE_SIZE_MB = 20


# --------------------------------------------------
# COMPLIANCE FRAMEWORK
# --------------------------------------------------

COMPLIANCE_FRAMEWORKS = [
    "Digital Personal Data Protection Act, 2023",
    "Digital Personal Data Protection Rules, 2025",
]