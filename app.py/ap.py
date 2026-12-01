
import sys
import streamlit as st
import tempfile
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.pdf_loader import extract_pdf
from ingestion.text_cleaner import clean_text
from ingestion.chunker import chunk_pages

from embeddings.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore

from retrieval.retriever import Retriever
from retrieval.relevance_checker import RelevanceChecker

from generation.evidence_checker import EvidenceChecker
from generation.llm_client import GroqClient
from generation.answer_validator import AnswerValidator


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Intelligent PDF RAG System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Intelligent PDF RAG System")

st.write(
    "Upload your PDF documents and ask questions "
    "to get answers grounded in your documents."
)


# --------------------------------------------------
# INITIALIZE COMPONENTS
# --------------------------------------------------

@st.cache_resource
def initialize_components():

    embedding_model = EmbeddingModel(
        model_name="BAAI/bge-base-en-v1.5"
    )

    vector_store = ChromaVectorStore(
        persist_directory="data/chroma_db",
        collection_name="pdf_documents"
    )

    retriever = Retriever(
        vector_store,
        embedding_model
    )

    relevance_checker = RelevanceChecker(0.45)

    evidence_checker = EvidenceChecker()

    groq_client = GroqClient()

    answer_validator = AnswerValidator(groq_client)

    return (
        embedding_model,
        vector_store,
        retriever,
        relevance_checker,
        evidence_checker,
        groq_client,
        answer_validator
    )


(
    embedding_model,
    vector_store,
    retriever,
    relevance_checker,
    evidence_checker,
    groq_client,
    answer_validator
) = initialize_components()


# --------------------------------------------------
# PDF UPLOAD SECTION
# --------------------------------------------------

st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


if st.sidebar.button("Process PDFs"):

    if not uploaded_files:

        st.sidebar.warning("Please upload at least one PDF.")

    else:

        total_chunks = 0

        progress = st.sidebar.progress(0)

        for index, uploaded_file in enumerate(uploaded_files):

            try:

                pdf_bytes = uploaded_file.getvalue()

                if not pdf_bytes:
                    st.sidebar.error(
                        f"{uploaded_file.name} is empty."
                    )
                    continue

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = Path(temp_file.name)

                try:

                    # Extract PDF pages
                    pages = extract_pdf(temp_path)

                    # Clean extracted text
                    for page in pages:
                        page["text"] = clean_text(page["text"])

                    # Divide pages into chunks
                    chunks = chunk_pages(pages)

                    if not chunks:
                        st.sidebar.warning(
                            f"No text found in {uploaded_file.name}."
                        )
                        continue

                    # Generate embeddings
                    embedded_chunks = embedding_model.embed_documents(
                        chunks
                    )

                    # Store chunks in ChromaDB
                    vector_store.add_chunks(embedded_chunks)

                    total_chunks += len(embedded_chunks)

                    st.sidebar.success(
                        f"Processed: {uploaded_file.name}"
                    )

                finally:

                    temp_path.unlink(missing_ok=True)

            except Exception as error:

                st.sidebar.error(
                    f"Error processing {uploaded_file.name}: {error}"
                )

            progress.progress((index + 1) / len(uploaded_files))

        st.sidebar.success(
            f"PDF processing completed. Total chunks: {total_chunks}"
        )


# --------------------------------------------------
# QUESTION-ANSWER SECTION
# --------------------------------------------------

st.divider()

st.subheader("💬 Ask a Question")

question = st.text_input(
    "Enter your question about the uploaded documents:"
)


if st.button("Get Answer"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Searching your documents..."):

                # Step 1: Retrieve relevant chunks
                retrieved_chunks = retriever.retrieve(
                    question,
                    top_k=5
                )

                if not retrieved_chunks:

                    st.warning(
                        "No relevant information was found in your documents."
                    )
                    st.stop()

                # Step 2: Check relevance
                relevance_result = (
                    relevance_checker.check_relevance(retrieved_chunks)
                )

                relevant_chunks = relevance_result["relevant_chunks"]

                if not relevance_result["is_relevant"] or not relevant_chunks:

                    st.warning(
                        "The retrieved information is not relevant enough "
                        "to answer your question."
                    )
                    st.stop()

                # Step 3: Prepare evidence
                evidence = evidence_checker.prepare_evidence(
                    relevant_chunks
                )

                if not evidence["has_evidence"]:

                    st.warning(
                        "No sufficient evidence was found in the documents."
                    )
                    st.stop()

                # Step 4: Check evidence sufficiency
                evidence_result = (
                    evidence_checker.check_evidence_sufficiency(
                        question,
                        evidence["context"],
                        groq_client
                    )
                )

                evidence_status = evidence_result["status"]

                st.write(
                    f"**Evidence status:** {evidence_status}"
                )

                if evidence_status == "INSUFFICIENT":

                    st.warning(
                        "The documents do not contain sufficient evidence "
                        "to answer this question."
                    )
                    st.stop()

                # Step 5: Generate answer
                with st.spinner("Generating your answer..."):

                    answer = groq_client.generate_answer(
                        question,
                        evidence["context"]
                    )

                # Step 6: Validate generated answer
                validation = answer_validator.validate_answer(
                    question,
                    evidence["context"],
                    answer
                )

                validation_status = validation["status"]

                st.write(
                    f"**Answer validation:** {validation_status}"
                )

                if validation_status == "INVALID":

                    st.warning(
                        "The generated answer could not be verified "
                        "against the document evidence."
                    )

                else:

                    st.subheader("📝 Answer")

                    st.write(answer)

                    # Step 7: Display sources
                    st.subheader("📖 Sources")

                    sources = evidence["sources"]

                    if sources:

                        displayed_sources = set()

                        for source in sources:

                            document_name = source.get(
                                "document_name",
                                "Unknown document"
                            )

                            page_number = source.get(
                                "page_number",
                                "Unknown"
                            )

                            source_key = (
                                document_name,
                                page_number
                            )

                            if source_key not in displayed_sources:

                                st.write(
                                    f"- **Document:** {document_name} "
                                    f"| **Page:** {page_number}"
                                )

                                displayed_sources.add(source_key)

                    else:

                        st.info("No source details available.")

                    st.caption(
                        f"Validation result: {validation_status}. "
                        f"Reason: {validation.get('reason', 'Not provided')}"
                    )

        except Exception as error:

            st.error(f"Something went wrong: {error}")
