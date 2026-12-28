import hashlib
import logging
import math
import os
from threading import Lock

import httpx
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import ResponseError
from pypdf import PdfReader

from .config import DATA_DIR, PROJECT_ROOT


logger = logging.getLogger(__name__)
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
VECTORSTORE_DIR = DATA_DIR / "fashion_chroma"
SUPPORTED_SUFFIXES = {".md", ".pdf", ".txt"}
_vectorstore: Chroma | None = None
_vectorstore_lock = Lock()
_llm = ChatOllama(model="llama3.1", temperature=0)


class RAGServiceError(RuntimeError):
    pass


def _ollama_service_error(error):
    if isinstance(error, ResponseError):
        logger.exception("Ollama rejected a RAG request.")
        return RAGServiceError(
            "Ollama could not process the RAG request. Check that llama3.1 and "
            "nomic-embed-text are installed."
        )
    logger.exception("Could not reach Ollama for the RAG request.")
    return RAGServiceError(
        "Could not reach Ollama. Start the Ollama service and try again."
    )


def _read_max_distance():
    value = os.environ.get("RAG_MAX_DISTANCE")
    if value is None:
        return None
    try:
        distance = float(value)
    except ValueError as error:
        raise ValueError(
            "RAG_MAX_DISTANCE must be a finite non-negative number."
        ) from error
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("RAG_MAX_DISTANCE must be a finite non-negative number.")
    return distance


MAX_DISTANCE = _read_max_distance()


def load_knowledge_base():
    if not KNOWLEDGE_BASE_DIR.is_dir():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {KNOWLEDGE_BASE_DIR}"
        )

    paths = sorted(
        path
        for path in KNOWLEDGE_BASE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(
            f"No .txt, .md, or .pdf files found in {KNOWLEDGE_BASE_DIR}"
        )

    documents = []
    for path in paths:
        source = (
            f"knowledge_base/{path.relative_to(KNOWLEDGE_BASE_DIR).as_posix()}"
        )
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            pages_with_text = 0
            for page_number, page in enumerate(reader.pages, start=1):
                page_content = (page.extract_text() or "").strip()
                if not page_content:
                    logger.warning(
                        "Skipping PDF page without extractable text: %s, page %d",
                        source,
                        page_number,
                    )
                    continue
                documents.append(
                    Document(
                        page_content=page_content,
                        metadata={"source": source, "page": page_number},
                    )
                )
                pages_with_text += 1
            if not pages_with_text:
                raise ValueError(f"PDF contains no extractable text: {source}")
            continue

        page_content = path.read_text(encoding="utf-8").strip()
        if not page_content:
            logger.warning("Skipping empty knowledge-base file: %s", source)
            continue
        documents.append(
            Document(page_content=page_content, metadata={"source": source})
        )

    if not documents:
        raise ValueError(
            f"No readable text found in {KNOWLEDGE_BASE_DIR}"
        )
    return documents


def _corpus_hash(documents):
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.metadata["source"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(document.metadata.get("page", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(document.page_content.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def build_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    with _vectorstore_lock:
        if _vectorstore is None:
            try:
                _vectorstore = _create_vectorstore()
            except (ResponseError, httpx.HTTPError, ConnectionError) as error:
                raise _ollama_service_error(error) from error
    return _vectorstore


def _create_vectorstore():
    documents = load_knowledge_base()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("Knowledge base produced no text chunks to index.")

    corpus_hash = _corpus_hash(documents)
    collection_name = f"fashion_kb_{corpus_hash[:16]}"
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
        collection_metadata={"corpus_sha256": corpus_hash},
    )

    existing_ids = set(vectorstore.get(include=["metadatas"]).get("ids", []))
    chunks_to_add = []
    ids_to_add = []
    for index, chunk in enumerate(chunks):
        chunk_hash = hashlib.sha256(
            (
                f"{index}\0{chunk.metadata['source']}\0"
                f"{chunk.metadata.get('page', '')}\0{chunk.page_content}"
            ).encode("utf-8")
        ).hexdigest()
        if chunk_hash not in existing_ids:
            chunks_to_add.append(chunk)
            ids_to_add.append(chunk_hash)

    if chunks_to_add:
        batch_size = 64
        for start in range(0, len(chunks_to_add), batch_size):
            end = start + batch_size
            vectorstore.add_documents(
                chunks_to_add[start:end],
                ids=ids_to_add[start:end],
            )

    return vectorstore


def search_with_scores(question, k=4):
    try:
        return build_vectorstore().similarity_search_with_score(question, k=k)
    except RAGServiceError:
        raise
    except (ResponseError, httpx.HTTPError, ConnectionError) as error:
        raise _ollama_service_error(error) from error


def ask_question(question):
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    try:
        results = search_with_scores(question, k=4)
        docs = [
            document
            for document, distance in results
            if MAX_DISTANCE is None or distance <= MAX_DISTANCE
        ]
        if not docs:
            return "Insufficient information in the knowledge base."

        context = "\n\n".join(
            (
                f"Source: {doc.metadata['source']}"
                + (
                    f", page {doc.metadata['page']}"
                    if "page" in doc.metadata
                    else ""
                )
                + f"\n{doc.page_content}"
            )
            for doc in docs
        )
        prompt = (
            "Answer in the same language as the question and use only the provided "
            "context. Cite the source path shown for each factual claim. If the "
            "context does not contain the answer, say that there is insufficient "
            "information instead of guessing.\n\n"
            f"Context:\n{context}\n\nQuestion:\n{question}\n"
        )
        return _llm.invoke(prompt).content
    except RAGServiceError:
        raise
    except (ResponseError, httpx.HTTPError, ConnectionError) as error:
        raise _ollama_service_error(error) from error
