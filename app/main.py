from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.rag import RAGService

app = FastAPI(title="RAG Research Assistant", version="0.1.0")
_service: RAGService | None = None

def service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService()
    return _service

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

@app.get("/health")
def health():
    return {"status": "ok", "service": "rag-research-assistant"}

@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    try:
        return service().ingest(file.filename or "upload", await file.read())
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Document indexing failed.") from exc

@app.post("/ask")
def ask(request: AskRequest):
    try:
        return service().answer(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Question processing failed.") from exc
