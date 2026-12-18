from pathlib import Path
from typing import List, Dict, Any, Union

from ingestion.pdf_extractor import extract_pdf_pages

from ingestion.text_cleaner import clean_extracted_pages

from ingestion.metadata_extractor import (
    extract_document_metadata,
    extract_page_metadata
)

from ingestion.document_chunker import chunk_document_pages

from retrieval.hybrid_search import HybridSearch


class LegalDocumentIngestion:
    """
    Complete ingestion pipeline for legal PDF documents.

    Extracts, cleans, processes and chunks legal documents.
    Builds and saves FAISS and BM25 indexes for retrieval.
    """

    def __init__(self):

        self.hybrid_search = None

        self.processed_documents = []

        self.all_chunks = []

    # --------------------------------------------------
    # PROCESS A SINGLE PDF
    # --------------------------------------------------

    def process_pdf(
        self,
        pdf_path: Union[str, Path]
    ) -> List[Dict[str, Any]]:
        """
        Extract and process one legal PDF.

        Returns:
            Processed metadata-rich chunks.
        """

        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Legal document not found: {pdf_path}"
            )

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(
                "Only PDF legal documents are supported."
            )

        # Step 1: Extract document metadata.
        document_metadata = extract_document_metadata(
            str(pdf_path)
        )

        # Step 2: Extract text page by page.
        extracted_pages = extract_pdf_pages(
            pdf_path
        )

        # Step 3: Clean extracted text.
        cleaned_pages = clean_extracted_pages(
            extracted_pages
        )

        # Step 4: Extract page-level legal references.
        enriched_pages = extract_page_metadata(
            cleaned_pages
        )

        # Step 5: Attach document source metadata.
        for page in enriched_pages:

            page["source"] = pdf_path.name

            page["document_name"] = (
                document_metadata["document_name"]
            )

            page["file_extension"] = (
                document_metadata["file_extension"]
            )

        # Step 6: Generate chunks.
        chunks = chunk_document_pages(
            enriched_pages
        )

        # Add document-level metadata to every chunk.
        for chunk in chunks:

            chunk["document_name"] = (
                document_metadata["document_name"]
            )

        if not chunks:
            raise ValueError(
                f"No usable text chunks found in {pdf_path.name}."
            )

        self.processed_documents.append(
            document_metadata
        )

        return chunks

    # --------------------------------------------------
    # PROCESS MULTIPLE LEGAL PDFS
    # --------------------------------------------------

    def process_documents(
        self,
        pdf_paths: List[Union[str, Path]]
    ) -> List[Dict[str, Any]]:
        """
        Process multiple legal PDF documents.

        Returns:
            Combined list of document chunks.
        """

        if not pdf_paths:
            raise ValueError(
                "No legal PDF documents were provided."
            )

        combined_chunks = []

        for pdf_path in pdf_paths:

            print(
                f"Processing legal document: {Path(pdf_path).name}"
            )

            chunks = self.process_pdf(
                pdf_path
            )

            # Ensure chunk IDs are unique across PDFs.
            for chunk in chunks:

                chunk["chunk_id"] = (
                    f"legal_chunk_{len(combined_chunks) + 1}"
                )

                combined_chunks.append(chunk)

            print(
                f"Generated {len(chunks)} chunks."
            )

        self.all_chunks = combined_chunks

        return combined_chunks

    # --------------------------------------------------
    # BUILD FAISS AND BM25 INDEXES
    # --------------------------------------------------

    def build_retrieval_indexes(self):
        """
        Build FAISS and BM25 indexes from processed chunks.
        """

        if not self.all_chunks:
            raise ValueError(
                "No processed chunks available. "
                "Process legal documents first."
            )

        print("Initializing hybrid retrieval system...")

        self.hybrid_search = HybridSearch()

        print("Building FAISS and BM25 indexes...")

        index_result = self.hybrid_search.build_indexes(
            self.all_chunks
        )

        print(
            f"Successfully indexed {index_result['total_chunks']} chunks."
        )

        return index_result

    # --------------------------------------------------
    # SAVE RETRIEVAL INDEXES
    # --------------------------------------------------

    def save_retrieval_indexes(self):
        """
        Save FAISS and BM25 indexes to configured directories.
        """

        if self.hybrid_search is None:
            raise ValueError(
                "Retrieval indexes have not been built."
            )

        self.hybrid_search.save_indexes()

        print("FAISS index saved successfully.")

        print("BM25 index saved successfully.")

    # --------------------------------------------------
    # COMPLETE INGESTION WORKFLOW
    # --------------------------------------------------

    def ingest(
        self,
        pdf_paths: List[Union[str, Path]]
    ) -> Dict[str, Any]:
        """
        Run the complete legal document ingestion pipeline.

        Steps:
            1. Process legal PDFs.
            2. Generate chunks.
            3. Build retrieval indexes.
            4. Save retrieval indexes.
        """

        # Process all legal PDFs.
        chunks = self.process_documents(
            pdf_paths
        )

        # Build FAISS and BM25 indexes.
        index_result = self.build_retrieval_indexes()

        # Save indexes.
        self.save_retrieval_indexes()

        return {
            "success": True,
            "total_documents": len(
                self.processed_documents
            ),
            "total_chunks": len(chunks),
            "vector_index_built": index_result[
                "vector_index_built"
            ],
            "keyword_index_built": index_result[
                "keyword_index_built"
            ],
            "documents": self.processed_documents
        }
