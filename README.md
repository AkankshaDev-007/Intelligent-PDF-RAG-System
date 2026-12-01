# 📚 Intelligent PDF RAG System
🚀 Live Demo: https://intelligent-pdf-rag-system.streamlit.app/

An intelligent PDF Question-Answering System built using **Retrieval-Augmented Generation (RAG)**. It allows users to upload PDF documents and ask questions, generating answers grounded in the information retrieved from those documents.

The system combines semantic search, vector embeddings, evidence checking, and Large Language Models (LLMs) to reduce unsupported answers and improve response reliability.

## 🚀 Features

- **PDF Upload:** Upload and process multiple PDF documents.
- **Text Extraction:** Extract text from PDF files using PyMuPDF.
- **Text Cleaning:** Normalize and clean extracted document content.
- **Token-Based Chunking:** Split text into overlapping chunks while preserving document and page metadata.
- **Semantic Embeddings:** Generate document and query embeddings using BAAI/bge-base-en-v1.5.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Semantic Retrieval:** Retrieve relevant document chunks based on user questions.
- **Relevance Filtering:** Filter retrieved chunks using similarity scores.
- **Evidence Checking:** Evaluate whether the retrieved context contains sufficient evidence.
- **LLM-Based Answer Generation:** Generate answers using the Groq API.
- **Answer Validation:** Validate generated answers against retrieved document evidence.
- **Source Attribution:** Display document names and page numbers used to generate answers.
- **Hallucination Reduction:** Reject questions when relevant or sufficient evidence is unavailable.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyMuPDF |
| Text Processing | Hugging Face Transformers |
| Embedding Model | BAAI/bge-base-en-v1.5 |
| Vector Database | ChromaDB |
| LLM API | Groq |
| Model Integration | Transformers |
| Version Control | Git and GitHub |

## 🏗️ System Architecture

The system follows this pipeline:

**Document Ingestion Pipeline**

PDF Upload → Text Extraction → Text Cleaning → Token Chunking → Embedding Generation → ChromaDB Storage

**Question Answering Pipeline**

User Question → Query Embedding → Semantic Retrieval → Relevance Filtering → Evidence Checking → Groq LLM → Answer Validation → Final Answer with Sources

## 📂 Project Structure

```text
pdf-rag-system/
│
├── app.py/
│   └── ap.py
│
├── config/
├── data/
├── embeddings/
│   └── embedding_model.py
│
├── evaluation/
│
├── generation/
│   ├── answer_validator.py
│   ├── evidence_checker.py
│   ├── llm_client.py
│   └── prompt_template.py
│
├── ingestion/
│   ├── pdf_loader.py
│   ├── text_cleaner.py
│   └── chunker.py
│
├── retrieval/
│   ├── relevance_checker.py
│   └── retriever.py
│
├── tests/
│
├── utils/
│
├── vectorstore/
│   └── chroma_store.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AkankshaDev-007/Intelligent-PDF-RAG-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Intelligent-PDF-RAG-System
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root and configure your Groq credentials:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_groq_model
```

Replace the placeholders with your own credentials. Never upload your `.env` file or API key to GitHub.

### 6. Run the Application

```bash
streamlit run app.py/ap.py
```

The Streamlit application will open in your browser.

## 💡 How to Use

1. Launch the Streamlit application.
2. Upload one or more PDF documents using the sidebar.
3. Click **Process PDFs** to extract, clean, chunk, embed, and store the document content.
4. Enter a question related to the uploaded documents.
5. Click **Get Answer**.
6. Review the evidence status, answer validation, generated response, and document sources.

If sufficient evidence is unavailable, the system is designed to reject unsupported answers rather than generate an ungrounded response.

## 🔐 Security

- API credentials are stored in environment variables.
- `.env` is excluded through `.gitignore`.
- Virtual environment and local ChromaDB files are excluded from version control.

## 🎯 Project Objective

The objective of this project is to build a document-grounded question-answering system that combines semantic retrieval and LLM-based reasoning with evidence verification and answer validation.

It demonstrates practical implementation of Retrieval-Augmented Generation, vector databases, semantic search, and LLM integration.

## 👩‍💻 Author

**Akanksha Yadav**

GitHub: [AkankshaDev-007](https://github.com/AkankshaDev-007)

---

⭐ If you find this project useful, consider giving the repository a star.
