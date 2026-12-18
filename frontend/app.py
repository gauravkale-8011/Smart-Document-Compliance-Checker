import streamlit as st
import requests

from typing import Optional


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Document Compliance Checker",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

DEFAULT_API_URL = "http://127.0.0.1:8000"

st.sidebar.title("⚙️ Settings")

API_URL = st.sidebar.text_input(
    "Backend API URL",
    value=DEFAULT_API_URL
).rstrip("/")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "latest_analysis" not in st.session_state:
    st.session_state["latest_analysis"] = None

if "latest_analysis_document_id" not in st.session_state:
    st.session_state["latest_analysis_document_id"] = None

if "uploaded_document_id" not in st.session_state:
    st.session_state["uploaded_document_id"] = None


# --------------------------------------------------
# API HELPER FUNCTIONS
# --------------------------------------------------

def handle_api_error(response):
    """
    Raise an informative error for unsuccessful API responses.
    """

    try:
        response.raise_for_status()

    except requests.RequestException as error:

        try:
            detail = response.json().get(
                "detail",
                "Unknown API error."
            )

        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"API request failed: {detail}"
        ) from error


def upload_document(uploaded_file):

    url = f"{API_URL}/api/documents/upload"

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "application/pdf"
        )
    }

    response = requests.post(
        url,
        files=files,
        timeout=120
    )

    handle_api_error(response)

    return response.json()


def get_documents():

    response = requests.get(
        f"{API_URL}/api/documents",
        timeout=30
    )

    handle_api_error(response)

    return response.json()


def run_compliance_check(document_id: int):

    response = requests.post(
        f"{API_URL}/api/compliance/check",
        json={
            "document_id": document_id
        },
        timeout=600
    )

    handle_api_error(response)

    return response.json()


def get_reports():

    response = requests.get(
        f"{API_URL}/api/reports",
        timeout=30
    )

    handle_api_error(response)

    return response.json()


def get_report(report_id: str):

    response = requests.get(
        f"{API_URL}/api/reports/{report_id}",
        timeout=30
    )

    handle_api_error(response)

    return response.json()


def ingest_legal_documents():

    response = requests.post(
        f"{API_URL}/api/legal-documents/ingest",
        timeout=1800
    )

    handle_api_error(response)

    return response.json()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📄 Smart Document Compliance Checker")

st.markdown(
    """
    ### Advanced RAG-Based Compliance Analysis

    Analyse agreements against:

    - Digital Personal Data Protection Act, 2023
    - Digital Personal Data Protection Rules, 2025

    Upload an agreement and receive AI-assisted compliance
    findings supported by retrieved legal evidence.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Legal Document Ingestion",
        "Upload Agreement",
        "Compliance Analysis",
        "Previous Reports"
    ]
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("Dashboard")

    try:

        documents_data = get_documents()

        reports_data = get_reports()

        total_documents = documents_data["total_documents"]

        total_reports = reports_data["total_reports"]

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Uploaded Agreements",
                total_documents
            )

        with col2:

            st.metric(
                "Generated Reports",
                total_reports
            )

        st.subheader("Recently Uploaded Agreements")

        if documents_data["documents"]:

            st.dataframe(
                documents_data["documents"],
                use_container_width=True
            )

        else:

            st.info(
                "No agreements have been uploaded yet."
            )

    except (requests.RequestException, RuntimeError) as error:

        st.error(
            "Unable to connect to the backend API."
        )

        st.caption(str(error))


# --------------------------------------------------
# LEGAL DOCUMENT INGESTION
# --------------------------------------------------

elif page == "Legal Document Ingestion":

    st.header("Legal Document Ingestion")

    st.write(
        """
        Process the official legal PDFs stored in your
        backend's `data/datasets/rulebooks` directory.

        The system will extract text, create chunks,
        generate embeddings and build FAISS and BM25 indexes.
        """
    )

    st.warning(
        "Make sure the DPDP Act and DPDP Rules PDFs "
        "are placed in the rulebooks directory before ingestion."
    )

    if st.button(
        "Build Legal Retrieval Indexes",
        type="primary"
    ):

        try:

            with st.spinner(
                "Processing legal documents and building indexes..."
            ):

                result = ingest_legal_documents()

            st.success(
                "Legal document ingestion completed successfully."
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Documents Processed",
                    result["total_documents"]
                )

            with col2:

                st.metric(
                    "Chunks Generated",
                    result["total_chunks"]
                )

            st.write(
                "FAISS Index:",
                "Built" if result["vector_index_built"] else "Not built"
            )

            st.write(
                "BM25 Index:",
                "Built" if result["keyword_index_built"] else "Not built"
            )

            st.subheader("Processed Documents")

            st.json(
                result["documents"]
            )

        except (requests.RequestException, RuntimeError) as error:

            st.error(
                "Legal document ingestion failed."
            )

            st.caption(str(error))


# --------------------------------------------------
# UPLOAD AGREEMENT
# --------------------------------------------------

elif page == "Upload Agreement":

    st.header("Upload Agreement")

    st.write(
        "Upload a PDF agreement for compliance analysis."
    )

    uploaded_file = st.file_uploader(
        "Choose an agreement PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.success(
            f"Selected file: {uploaded_file.name}"
        )

        st.write(
            f"File size: {uploaded_file.size / 1024:.2f} KB"
        )

        if st.button(
            "Upload Agreement",
            type="primary"
        ):

            try:

                with st.spinner("Uploading agreement..."):

                    result = upload_document(
                        uploaded_file
                    )

                st.success(
                    result["message"]
                )

                st.session_state["uploaded_document_id"] = (
                    result["document_id"]
                )

                st.session_state["uploaded_document_name"] = (
                    result["document_name"]
                )

                st.session_state["latest_analysis"] = None

                st.session_state["latest_analysis_document_id"] = None

                st.info(
                    f"Document ID: {result['document_id']}"
                )

                st.write(
                    "Your agreement is ready for compliance analysis."
                )

            except (requests.RequestException, RuntimeError) as error:

                st.error("Document upload failed.")

                st.caption(str(error))


# --------------------------------------------------
# COMPLIANCE ANALYSIS
# --------------------------------------------------

elif page == "Compliance Analysis":

    st.header("Compliance Analysis")

    st.write(
        """
        Select an uploaded agreement to perform
        AI-assisted compliance analysis.
        """
    )

    try:

        documents_data = get_documents()

        documents = documents_data["documents"]

        if not documents:

            st.warning(
                "Please upload an agreement before starting analysis."
            )

        else:

            document_options = {
                (
                    f"{document['document_name']} "
                    f"(ID: {document['id']})"
                ): document["id"]
                for document in documents
            }

            selected_document = st.selectbox(
                "Select Agreement",
                list(document_options.keys())
            )

            selected_document_id = document_options[
                selected_document
            ]

            previous_document_id = st.session_state[
                "latest_analysis_document_id"
            ]

            if previous_document_id != selected_document_id:

                st.session_state["latest_analysis"] = None

                st.session_state["latest_analysis_document_id"] = (
                    selected_document_id
                )

            if st.button(
                "Run Compliance Analysis",
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Analysing agreement using Advanced RAG..."
                    ):

                        result = run_compliance_check(
                            selected_document_id
                        )

                    st.session_state["latest_analysis"] = result

                    st.session_state["latest_analysis_document_id"] = (
                        selected_document_id
                    )

                    st.success(
                        "Compliance analysis completed successfully."
                    )

                except (requests.RequestException, RuntimeError) as error:

                    st.error(
                        "Compliance analysis failed."
                    )

                    st.caption(str(error))

            # Display analysis results.
            result = st.session_state["latest_analysis"]

            if result is not None and (
                st.session_state["latest_analysis_document_id"]
                == selected_document_id
            ):

                st.divider()

                st.subheader("Compliance Findings")

                st.write(
                    result["analysis"]
                )

                st.subheader("Citation Validation")

                citation_data = result.get(
                    "citation_validation"
                )

                if citation_data:

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Total Citations",
                            citation_data["total_citations"]
                        )

                    with col2:

                        st.metric(
                            "Supported Citations",
                            len(citation_data["supported_citations"])
                        )

                    with col3:

                        st.metric(
                            "Citation Support",
                            f"{citation_data['citation_support_percentage']}%"
                        )

                    st.write(
                        "Validation Status:",
                        citation_data["validation_status"]
                    )

                    with st.expander("Supported Citations"):

                        st.write(
                            citation_data["supported_citations"]
                        )

                    with st.expander("Unsupported Citations"):

                        st.write(
                            citation_data["unsupported_citations"]
                        )

                st.info(
                    f"Report ID: {result['report_id']}"
                )

    except (requests.RequestException, RuntimeError) as error:

        st.error(
            "Unable to retrieve uploaded agreements."
        )

        st.caption(str(error))


# --------------------------------------------------
# PREVIOUS REPORTS
# --------------------------------------------------

elif page == "Previous Reports":

    st.header("Previous Compliance Reports")

    try:

        reports_data = get_reports()

        reports = reports_data["reports"]

        if not reports:

            st.info(
                "No compliance reports are available."
            )

        else:

            st.dataframe(
                reports,
                use_container_width=True
            )

            report_ids = [
                report["report_id"]
                for report in reports
            ]

            selected_report_id = st.selectbox(
                "Select Report",
                report_ids
            )

            if st.button("View Selected Report"):

                report = get_report(
                    selected_report_id
                )

                st.subheader("Compliance Analysis")

                st.write(
                    report["analysis"]
                )

                st.subheader("Citation Validation")

                st.json(
                    report["citation_validation"]
                )

                st.subheader("Retrieved Legal Evidence")

                for index, document in enumerate(
                    report["retrieved_documents"],
                    start=1
                ):

                    with st.expander(
                        f"Evidence {index}"
                    ):

                        st.write(
                            "Source:",
                            document.get("source", "Unknown")
                        )

                        st.write(
                            "Page:",
                            document.get("page_number", "Unknown")
                        )

                        st.write(
                            "Section:",
                            document.get("section", "Unknown")
                        )

                        st.write(
                            document.get("text", "")
                        )

    except (requests.RequestException, RuntimeError) as error:

        st.error(
            "Unable to retrieve previous reports."
        )

        st.caption(str(error))


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    """
    Smart Document Compliance Checker |
    Advanced Retrieval-Augmented Generation (RAG)

    This application provides AI-assisted compliance analysis,
    not legal advice or a final legal determination.
    """
)