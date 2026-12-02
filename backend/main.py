import os
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tempfile
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from document_processor import chunk_documents, extract_text_from_pdf
from rag_pipeline import query_documents, reset_chain, stream_query_documents
from vector_store import (
    add_documents,
    delete_document_by_name,
    get_document_list,
    get_embeddings,
    get_reranker,
    reset_vector_store,
)


# Load environment variables from .env file
load_dotenv()

MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload embedding and reranker models at boot so chat calls don't hang."""
    await run_in_threadpool(get_embeddings)
    await run_in_threadpool(get_reranker)
    yield



# ── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DocuMind API",
    description="RAG-powered document Q&A backend",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PrivateNetworkCORSMiddleware(BaseHTTPMiddleware):
    """Allow localhost calls from Cursor/VS Code preview and similar hosts."""

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.method == "OPTIONS" and request.headers.get(
            "access-control-request-private-network"
        ):
            origin = request.headers.get("origin", "*")
            return Response(
                status_code=200,
                headers={
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Methods": "*",
                    "Access-Control-Allow-Headers": request.headers.get(
                        "access-control-request-headers", "*"
                    ),
                    "Access-Control-Allow-Private-Network": "true",
                },
            )
        response = await call_next(request)
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response


app.add_middleware(PrivateNetworkCORSMiddleware)


# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str


class SourceCitation(BaseModel):
    file: str
    page: int | str
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]


# ── Serve Frontend ───────────────────────────────────────────────────────────
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))


# ── Ingest Helper Functions ──────────────────────────────────────────────────
def _process_and_store_pdf(file_path: str, filename: str):
    """Worker function to parse, chunk, deduplicate, and store PDF content."""
    documents = extract_text_from_pdf(file_path, filename)
    if not documents:
        raise HTTPException(
            status_code=422,
            detail="Could not extract text from this PDF. It may be scanned or image-based.",
        )
    chunks = chunk_documents(documents)
    # Deduplicate: replace old chunks for this file if present
    delete_document_by_name(filename)
    add_documents(chunks)
    return len(documents), len(chunks)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Frontend"])
async def root():

    """Serve the DocuMind frontend app."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/style.css", include_in_schema=False)
async def frontend_css():
    return FileResponse(os.path.join(FRONTEND_DIR, "style.css"))


@app.get("/app.js", include_in_schema=False)
async def frontend_js():
    return FileResponse(os.path.join(FRONTEND_DIR, "app.js"))


@app.get("/health", tags=["Health"])
async def health():
    return {"message": "DocuMind API is running!", "status": "ok"}


@app.post("/upload", tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF file (max 20MB). It will be parsed, chunked, embedded,
    and stored in ChromaDB (replacing existing chunks if re-uploaded).
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 20MB limit.",
        )

    # Clean basename to avoid path traversal
    safe_filename = os.path.basename(file.filename)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        pages_count, chunks_count = await run_in_threadpool(
            _process_and_store_pdf, tmp_path, safe_filename
        )
        return {
            "success": True,
            "filename": safe_filename,
            "pages": pages_count,
            "chunks": chunks_count,
            "message": f"'{safe_filename}' processed — {pages_count} pages, {chunks_count} chunks indexed.",
        }
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest, x_session_id: Optional[str] = Header(None)):
    """Ask a question about your uploaded documents (JSON response)."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    docs = await run_in_threadpool(get_document_list)
    if not docs:
        return ChatResponse(
            answer="Please upload at least one PDF document first — I need something to work with.",
            sources=[],
        )

    session_id = x_session_id or "default"
    try:
        result = await run_in_threadpool(query_documents, request.question, session_id)
        return ChatResponse(answer=result["answer"], sources=result["sources"])
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to process chat request.",
        ) from exc


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest, x_session_id: Optional[str] = Header(None)):
    """Ask a question with Server-Sent Events (SSE) token streaming."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    docs = await run_in_threadpool(get_document_list)
    if not docs:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF document first.",
        )

    session_id = x_session_id or "default"
    return StreamingResponse(
        stream_query_documents(request.question, session_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/chat", tags=["Chat"])
async def clear_chat_session(x_session_id: Optional[str] = Header(None)):
    """Clear conversation history for the current session without deleting documents."""
    session_id = x_session_id or "default"
    reset_chain(session_id)
    return {"success": True, "message": "Conversation history cleared."}


@app.get("/documents", tags=["Documents"])
async def list_documents():
    """Return a list of all uploaded document filenames."""
    docs = await run_in_threadpool(get_document_list)
    return {"documents": docs, "count": len(docs)}


@app.delete("/documents/{filename}", tags=["Documents"])
async def delete_document(filename: str):
    """Delete a single document and its vector chunks."""
    safe_filename = os.path.basename(filename)
    success = await run_in_threadpool(delete_document_by_name, safe_filename)
    if success:
        return {
            "success": True,
            "message": f"Document '{safe_filename}' deleted successfully.",
        }
    raise HTTPException(
        status_code=404,
        detail=f"Could not delete '{safe_filename}'. Document may not exist.",
    )


@app.delete("/reset", tags=["Documents"])
async def reset_all():
    """Clear all documents and reset all chat session memories."""
    await run_in_threadpool(reset_vector_store)
    reset_chain(None)
    return {"success": True, "message": "All documents and chat history have been cleared."}


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
