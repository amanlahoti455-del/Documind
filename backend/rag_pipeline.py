import os
import json
import uuid
from typing import Any, Dict, Generator, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from vector_store import get_vector_store, rerank_documents

# ── System Prompts ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are DocuMind, an intelligent and friendly document assistant.
Your job is to answer questions based ONLY on the provided context from the user's uploaded documents.

Guidelines:
- Answer clearly and concisely.
- If the answer is found in the context, provide it with confidence.
- If the answer is NOT in the provided context, say: "I couldn't find that information in your uploaded documents."
- Do NOT make up or infer information beyond what is in the context.
- When relevant, mention which document or page the answer comes from.

Context from user's documents:
{context}"""

REWRITE_SYSTEM_PROMPT = """Given a conversation history and a follow-up user question, rephrase the follow-up question into a standalone question that can be understood without the conversation history. Do NOT answer the question, just reformulate it if needed, or return it as-is if it is already standalone."""


# ── LLM Factory ──────────────────────────────────────────────────────────────
def get_llm(model_name: str = "llama-3.3-70b-versatile", temperature: float = 0.2) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set — add it to your .env file.")
    return ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=1024,
    )


# ── Per-Session Chat History Store ────────────────────────────────────────────
_sessions: Dict[str, List[BaseMessage]] = {}


def _validate_session_id(session_id: str) -> str:
    """Ensure session_id is a valid non-empty string."""
    if not session_id or not isinstance(session_id, str):
        return "default"
    try:
        uuid.UUID(session_id)
        return session_id
    except ValueError:
        return "default"


def get_session_history(session_id: str) -> List[BaseMessage]:
    sid = _validate_session_id(session_id)
    if sid not in _sessions:
        _sessions[sid] = []
    return _sessions[sid]


def reset_chain(session_id: str = None):
    """Clear conversation history for a specific session or all sessions."""
    global _sessions
    if session_id:
        sid = _validate_session_id(session_id)
        _sessions[sid] = []
        print(f"[OK] Chat history cleared for session {sid}.")
    else:
        _sessions = {}
        print("[OK] All chat session histories cleared.")


# ── Query Rewriting ───────────────────────────────────────────────────────────
def contextualize_query(question: str, history: List[BaseMessage]) -> str:
    """
    If chat history is empty, return raw question.
    Otherwise, rewrite follow-up question into a standalone search query.
    """
    if not history:
        return question

    try:
        llm = get_llm(temperature=0.0)
        prompt = ChatPromptTemplate.from_messages([
            ("system", REWRITE_SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ])
        chain = prompt | llm | StrOutputParser()
        standalone_query = chain.invoke({
            "chat_history": history[-10:],
            "question": question,
        }).strip()
        return standalone_query if standalone_query else question
    except Exception as e:
        print(f"Query rewrite fallback note: {e}")
        return question


# ── Citation Extraction ───────────────────────────────────────────────────────
def _extract_citations(docs: List[Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    seen: set = set()
    for doc in docs:
        src = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        key = f"{src}::p{page}"
        if key not in seen:
            seen.add(key)
            sources.append({
                "file": src,
                "page": page,
                "snippet": doc.page_content[:220].strip() + "…",
            })
    return sources


# ── Standard JSON Query Function (Two-Stage RAG) ─────────────────────────────
def query_documents(question: str, session_id: str = "default") -> Dict[str, Any]:
    """
    Two-Stage RAG Pipeline:
    Stage 1: Bi-Encoder vector search in ChromaDB (Retrieve Top-20 candidates)
    Stage 2: Cross-Encoder Reranker (Rerank top 20 candidates down to Top-5 snippets)
    """
    history = get_session_history(session_id)

    # 1. Contextualize query if history exists
    search_query = contextualize_query(question, history)

    # 2. Stage 1 Retrieval: Bi-Encoder Candidate Search (K=20)
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 20},
    )
    candidate_docs = retriever.invoke(search_query)

    # 3. Stage 2 Reranking: Cross-Encoder Joint Attention Scoring (Top-5)
    docs = rerank_documents(search_query, candidate_docs, top_k=5)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)

    # 4. LLM Response Generation
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "chat_history": history[-10:],
        "question": question,
    })

    # 5. Append turn to session history
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
    _sessions[_validate_session_id(session_id)] = history[-10:]

    # 6. Build citations
    sources = _extract_citations(docs)
    return {"answer": answer, "sources": sources}


# ── Streaming Token Generator (Two-Stage RAG) ─────────────────────────────────
def stream_query_documents(question: str, session_id: str = "default") -> Generator[str, None, None]:
    """
    Stream LLM tokens over Server-Sent Events (SSE) with Two-Stage Reranked Retrieval.
    """
    history = get_session_history(session_id)

    # 1. Contextualize query
    search_query = contextualize_query(question, history)

    # 2. Stage 1 Retrieval: Bi-Encoder Candidate Search (K=20)
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 20},
    )
    candidate_docs = retriever.invoke(search_query)

    # 3. Stage 2 Reranking: Cross-Encoder Reranking (Top-5)
    docs = rerank_documents(search_query, candidate_docs, top_k=5)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    sources = _extract_citations(docs)

    # 4. Yield sources event first
    yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

    # 5. Stream tokens
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    full_answer = ""
    for chunk in chain.stream({
        "context": context,
        "chat_history": history[-10:],
        "question": question,
    }):
        full_answer += chunk
        yield f"data: {json.dumps({'type': 'token', 'text': chunk})}\n\n"

    # 6. Append turn to session history
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=full_answer))
    _sessions[_validate_session_id(session_id)] = history[-10:]

    # 7. Yield done event
    yield f"data: {json.dumps({'type': 'done'})}\n\n"
