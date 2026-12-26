# RAG Research Assistant

A document-grounded research assistant built with **Retrieval-Augmented Generation (RAG)**. Upload PDF/TXT files, ask questions, and receive answers with source citations. The system retrieves relevant chunks before calling an LLM and explicitly abstains when the supplied documents do not contain enough evidence.

## Features
- PDF and TXT ingestion with page-aware extraction
- Configurable chunking with overlap and metadata
- OpenAI embeddings + Chroma persistent vector store
- Context-grounded answer prompt with citation instructions
- Source excerpts and similarity scores returned with answers
- Retrieval evaluation using Recall@K and reciprocal rank
- FastAPI backend and Streamlit interface
- Pytest coverage for chunking, prompt construction, and evaluation metrics

## Architecture
`Documents -> Extract -> Chunk -> Embed -> Chroma`
`Question -> Embed -> Retrieve top-k -> Grounded prompt -> LLM -> Answer + sources`

## Quick start
1. Create an environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\\Scripts\\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
3. Start the API:
   ```bash
   uvicorn app.main:app --reload
   ```
4. In another terminal, launch the UI:
   ```bash
   streamlit run ui/streamlit_app.py
   ```
5. Open the Streamlit URL, upload documents, then ask questions.

## API
- `POST /documents` — upload a PDF/TXT file
- `POST /ask` — ask a question against indexed documents
- `GET /health` — health check

Interactive API docs are available at `/docs`.

## Evaluation
Run:
```bash
pytest -q
python -m eval.run
```
The evaluation script measures retrieval quality on a small, transparent sample dataset with known relevant source IDs. It does **not** claim to measure factual correctness of an LLM's generated answers.

## Configuration
See `.env.example`. The default model names can be changed without modifying application code.

## Responsible use and limitations
- Answers depend on the quality and coverage of uploaded documents.
- Similarity scores are retrieval signals, not calibrated probabilities.
- LLM output can still be incorrect; verify important claims against cited passages.
- API usage may incur provider charges. Never commit API keys or private documents.

## Tech stack
Python, FastAPI, Streamlit, OpenAI API, ChromaDB, PyPDF, Pytest.
