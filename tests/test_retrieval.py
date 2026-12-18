import numpy as np
import pytest

from unittest.mock import MagicMock

from retrieval.vector_search import VectorSearch
from retrieval.keyword_search import KeywordSearch
from retrieval.rrf import ReciprocalRankFusion
from retrieval.hybrid_search import HybridSearch
from retrieval.reranker import Reranker


# ==================================================
# SAMPLE DOCUMENT CHUNKS
# ==================================================

@pytest.fixture
def sample_chunks():

    return [
        {
            "chunk_id": "chunk_1",
            "text": "Organisations must protect personal data using security safeguards.",
            "source": "DPDP_Act.pdf",
            "page_number": 5,
            "section": "Section 8",
            "section_references": ["Section 8"]
        },
        {
            "chunk_id": "chunk_2",
            "text": "Personal data processing requires a lawful purpose.",
            "source": "DPDP_Act.pdf",
            "page_number": 7,
            "section": "Section 4",
            "section_references": ["Section 4"]
        },
        {
            "chunk_id": "chunk_3",
            "text": "Data principals have rights regarding their personal data.",
            "source": "DPDP_Act.pdf",
            "page_number": 10,
            "section": "Section 11",
            "section_references": ["Section 11"]
        }
    ]


@pytest.fixture
def mock_embeddings():

    return np.array(
        [
            [1.0] + [0.0] * 383,
            [0.0, 1.0] + [0.0] * 382,
            [0.0, 0.0, 1.0] + [0.0] * 381
        ],
        dtype=np.float32
    )


# ==================================================
# VECTOR SEARCH TESTS
# ==================================================

def test_vector_search_lazy_initialization():

    vector_search = VectorSearch()

    assert vector_search.index is None

    assert vector_search._embedding_model is None


def test_vector_search_build_index(sample_chunks, mock_embeddings):

    vector_search = VectorSearch()

    vector_search._embedding_model = MagicMock()

    vector_search._embedding_model.generate_embeddings.return_value = (
        mock_embeddings
    )

    index = vector_search.build_index(sample_chunks)

    assert index.ntotal == 3

    assert len(vector_search.chunks) == 3


def test_vector_search_empty_chunks():

    vector_search = VectorSearch()

    with pytest.raises(ValueError):

        vector_search.build_index([])


def test_vector_search_invalid_query():

    vector_search = VectorSearch()

    with pytest.raises(ValueError):

        vector_search.search("")


def test_vector_search_invalid_top_k():

    vector_search = VectorSearch()

    with pytest.raises(ValueError):

        vector_search.search(
            query="personal data",
            top_k=0
        )


def test_vector_search_valid_search(sample_chunks, mock_embeddings):

    vector_search = VectorSearch()

    vector_search._embedding_model = MagicMock()

    vector_search._embedding_model.generate_embeddings.return_value = (
        mock_embeddings
    )

    vector_search._embedding_model.generate_embedding.return_value = (
        mock_embeddings[0]
    )

    vector_search.build_index(sample_chunks)

    results = vector_search.search(
        query="security safeguards",
        top_k=2
    )

    assert isinstance(results, list)

    assert len(results) == 2

    assert all("chunk_id" in result for result in results)

    assert all("vector_score" in result for result in results)


def test_vector_search_invalid_embedding_dimensions(sample_chunks):

    vector_search = VectorSearch()

    vector_search._embedding_model = MagicMock()

    vector_search._embedding_model.generate_embeddings.return_value = (
        np.array([[1.0, 0.0]], dtype=np.float32)
    )

    with pytest.raises(ValueError):

        vector_search.build_index(sample_chunks)


def test_vector_search_save_and_load(
    sample_chunks,
    mock_embeddings,
    tmp_path
):

    vector_search = VectorSearch()

    vector_search._embedding_model = MagicMock()

    vector_search._embedding_model.generate_embeddings.return_value = (
        mock_embeddings
    )

    vector_search.index_path = tmp_path / "document_index.faiss"

    vector_search.metadata_path = tmp_path / "document_chunks.npy"

    vector_search.build_index(sample_chunks)

    vector_search.save_index()

    assert vector_search.index_path.exists()

    assert vector_search.metadata_path.exists()

    loaded_search = VectorSearch()

    loaded_search.index_path = vector_search.index_path

    loaded_search.metadata_path = vector_search.metadata_path

    loaded_search.load_index()

    assert loaded_search.index.ntotal == 3

    assert len(loaded_search.chunks) == 3


# ==================================================
# KEYWORD SEARCH TESTS
# ==================================================

def test_keyword_search_build_index(sample_chunks):

    keyword_search = KeywordSearch()

    bm25 = keyword_search.build_index(sample_chunks)

    assert bm25 is not None

    assert len(keyword_search.chunks) == 3


def test_keyword_search_results(sample_chunks):

    keyword_search = KeywordSearch()

    keyword_search.build_index(sample_chunks)

    results = keyword_search.search(
        "personal data security",
        top_k=2
    )

    assert isinstance(results, list)

    assert len(results) <= 2

    assert all(
        "bm25_score" in result
        for result in results
    )


def test_keyword_search_empty_chunks():

    keyword_search = KeywordSearch()

    with pytest.raises(ValueError):

        keyword_search.build_index([])


def test_keyword_search_invalid_query():

    keyword_search = KeywordSearch()

    with pytest.raises(ValueError):

        keyword_search.search("")


def test_keyword_search_invalid_top_k():

    keyword_search = KeywordSearch()

    with pytest.raises(ValueError):

        keyword_search.search(
            query="personal data",
            top_k=0
        )


def test_keyword_search_tokenize():

    keyword_search = KeywordSearch()

    tokens = keyword_search.tokenize(
        "Personal Data Security"
    )

    assert tokens == [
        "personal",
        "data",
        "security"
    ]


def test_keyword_search_no_matching_terms(sample_chunks):

    keyword_search = KeywordSearch()

    keyword_search.build_index(sample_chunks)

    results = keyword_search.search(
        "xyzabc123",
        top_k=3
    )

    assert isinstance(results, list)


# ==================================================
# RECIPROCAL RANK FUSION TESTS
# ==================================================

def test_rrf_fusion():

    vector_results = [
        {
            "chunk_id": "chunk_1",
            "text": "Security safeguards."
        },
        {
            "chunk_id": "chunk_2",
            "text": "Personal data processing."
        }
    ]

    keyword_results = [
        {
            "chunk_id": "chunk_2",
            "text": "Personal data processing."
        },
        {
            "chunk_id": "chunk_3",
            "text": "Data principal rights."
        }
    ]

    rrf = ReciprocalRankFusion()

    results = rrf.fuse(
        vector_results,
        keyword_results,
        top_k=3
    )

    assert len(results) == 3

    assert results[0]["chunk_id"] == "chunk_2"

    assert "rrf_score" in results[0]

    assert results[0]["vector_rank"] == 2

    assert results[0]["keyword_rank"] == 1


def test_rrf_empty_results():

    rrf = ReciprocalRankFusion()

    results = rrf.fuse([], [], top_k=5)

    assert results == []


def test_rrf_invalid_top_k():

    rrf = ReciprocalRankFusion()

    with pytest.raises(ValueError):

        rrf.fuse([], [], top_k=0)


def test_rrf_invalid_rrf_k():

    with pytest.raises(ValueError):

        ReciprocalRankFusion(rrf_k=0)


def test_rrf_duplicate_chunk_ids():

    vector_results = [
        {"chunk_id": "chunk_1", "text": "Security"},
        {"chunk_id": "chunk_1", "text": "Security duplicate"}
    ]

    keyword_results = [
        {"chunk_id": "chunk_1", "text": "Security"}
    ]

    rrf = ReciprocalRankFusion()

    results = rrf.fuse(
        vector_results,
        keyword_results,
        top_k=5
    )

    chunk_ids = [
        result["chunk_id"]
        for result in results
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


# ==================================================
# HYBRID SEARCH TESTS
# ==================================================

def test_hybrid_search_build_indexes(sample_chunks):

    hybrid_search = HybridSearch()

    hybrid_search.vector_search = MagicMock()

    hybrid_search.keyword_search = MagicMock()

    result = hybrid_search.build_indexes(sample_chunks)

    assert result["total_chunks"] == 3

    assert result["vector_index_built"] is True

    assert result["keyword_index_built"] is True

    hybrid_search.vector_search.build_index.assert_called_once_with(
        sample_chunks
    )

    hybrid_search.keyword_search.build_index.assert_called_once_with(
        sample_chunks
    )


def test_hybrid_search_empty_chunks():

    hybrid_search = HybridSearch()

    with pytest.raises(ValueError):

        hybrid_search.build_indexes([])


def test_hybrid_search_invalid_query():

    hybrid_search = HybridSearch()

    with pytest.raises(ValueError):

        hybrid_search.search("")


def test_hybrid_search_search(sample_chunks):

    hybrid_search = HybridSearch()

    hybrid_search.vector_search = MagicMock()

    hybrid_search.keyword_search = MagicMock()

    hybrid_search.rrf = MagicMock()

    hybrid_search.vector_search.search.return_value = [
        sample_chunks[0]
    ]

    hybrid_search.keyword_search.search.return_value = [
        sample_chunks[1]
    ]

    hybrid_search.rrf.fuse.return_value = [
        sample_chunks[0]
    ]

    results = hybrid_search.search(
        query="personal data security",
        final_top_k=5
    )

    assert len(results) == 1

    hybrid_search.vector_search.search.assert_called_once()

    hybrid_search.keyword_search.search.assert_called_once()

    hybrid_search.rrf.fuse.assert_called_once()

    assert hybrid_search.rrf.fuse.call_args.kwargs["top_k"] == 5


# ==================================================
# RERANKER TESTS
# ==================================================

def test_reranker_results():

    reranker = Reranker.__new__(Reranker)

    reranker.model = MagicMock()

    reranker.model.predict.return_value = [
        0.2,
        0.9,
        0.5
    ]

    documents = [
        {
            "chunk_id": "chunk_1",
            "text": "Personal data processing."
        },
        {
            "chunk_id": "chunk_2",
            "text": "Security safeguards for personal data."
        },
        {
            "chunk_id": "chunk_3",
            "text": "Data principal rights."
        }
    ]

    results = reranker.rerank(
        query="How to protect personal data?",
        documents=documents,
        top_k=2
    )

    assert len(results) == 2

    assert results[0]["chunk_id"] == "chunk_2"

    assert results[0]["reranker_score"] == 0.9


def test_reranker_empty_documents():

    reranker = Reranker.__new__(Reranker)

    reranker.model = MagicMock()

    results = reranker.rerank(
        query="Personal data security",
        documents=[]
    )

    assert results == []


def test_reranker_invalid_query():

    reranker = Reranker.__new__(Reranker)

    with pytest.raises(ValueError):

        reranker.rerank(
            query="",
            documents=[]
        )


def test_reranker_invalid_top_k():

    reranker = Reranker.__new__(Reranker)

    with pytest.raises(ValueError):

        reranker.rerank(
            query="Personal data security",
            documents=[],
            top_k=0
        )