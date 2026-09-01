import os
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["FORCE_TF_AVAILABLE"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pymupdf as fitz  # PyMuPDF (updated import)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List


def extract_text_from_pdf(file_path: str, filename: str) -> List[Document]:
    """
    Extract text from a PDF file page by page.
    Returns a list of LangChain Document objects with page metadata.
    """
    doc = fitz.open(file_path)
    documents = []
    total_pages = len(doc)

    for page_num in range(total_pages):
        page = doc[page_num]
        text = page.get_text("text")

        if text.strip():  # Skip empty pages
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_num + 1,
                        "total_pages": total_pages,
                    },
                )
            )

    doc.close()
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split large document pages into smaller overlapping chunks.
    Smaller chunks = better retrieval precision.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    return chunks
