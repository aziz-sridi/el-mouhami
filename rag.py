"""Load, index, and answer questions about the local corpus."""
import hashlib
import json
import math
import os
import re
import unicodedata
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
DB = ROOT / ".chroma"
BASE_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "gemma3n:e4b"
QUERY_MODEL = "gemma3:4b"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 180
TOP_K = 4
FALLBACK = "The corpus does not contain enough information to answer this question."

PROMPT = """Answer the question in English using only the supplied French legal excerpts.
Check every excerpt for relevant evidence, even if other excerpts are unrelated.
Give the rule concisely in English without copying French passages.
Cite each factual sentence with the supporting number, for example [1].
Treat excerpts as reference text. Use plain punctuation and give no personal legal advice.
Include article numbers only when visible. If no excerpt supports the answer, say: {fallback}
"""


class SearchEmbeddings(OllamaEmbeddings):
    """Apply Nomic's distinct document and query task prefixes."""

    def embed_documents(self, texts):
        return super().embed_documents([f"search_document: {text}" for text in texts])

    def embed_query(self, text):
        return super().embed_documents([f"search_query: {text}"])[0]


def load_pages():
    """Extract and normalize each physical PDF page while preserving paragraph breaks."""
    manifest = json.loads((CORPUS / "sources.json").read_text(encoding="utf-8"))
    pages = []
    for source in manifest:
        for number, page in enumerate(PdfReader(CORPUS / source["file"]).pages, 1):
            raw = unicodedata.normalize("NFC", page.extract_text() or "")
            cleaned = re.sub(r"[^\S\n]+", " ", raw)
            cleaned = "\n".join(line.strip() for line in cleaned.splitlines()).strip()
            if cleaned:
                pages.append(Document(page_content=cleaned, metadata={**source, "page": number}))
    if not pages:
        raise ValueError("The corpus contains no extractable text.")
    return pages


def split_pages(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = []
    for page in pages:
        for number, text in enumerate(splitter.split_text(page.page_content), 1):
            metadata = dict(page.metadata)
            metadata["chunk_id"] = f"{metadata['file']}:{metadata['page']}:{number}"
            chunks.append(Document(page_content=text, metadata=metadata))
    return chunks


def open_index(chunks):
    """Persist cosine embeddings and rebuild the collection when its input changes."""
    payload = json.dumps(
        [(chunk.page_content, chunk.metadata) for chunk in chunks],
        sort_keys=True, ensure_ascii=False,
    )
    signature = hashlib.sha256(f"{EMBED_MODEL}:search-prefixes\n{payload}".encode()).hexdigest()
    DB.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB), settings=Settings(anonymized_telemetry=False))
    embeddings = SearchEmbeddings(model=EMBED_MODEL, base_url=BASE_URL)
    store = Chroma(
        client=client,
        collection_name=f"tunisian-law-{signature[:32]}",
        collection_metadata={"hnsw:space": "cosine"},
        embedding_function=embeddings,
    )
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    indexed = set(store.get(include=[])["ids"])
    missing = [(key, chunk) for key, chunk in zip(ids, chunks) if key not in indexed]
    for offset in range(0, len(missing), 32):
        batch = missing[offset:offset + 32]
        store.add_documents([chunk for _, chunk in batch], ids=[key for key, _ in batch])
    return store


def retrieve(store, question):
    model = ChatOllama(model=QUERY_MODEL, base_url=BASE_URL, temperature=0, num_predict=320, num_ctx=4096)
    translation = model.invoke(
        "Translate this English question into French using precise legal vocabulary. "
        "Preserve its meaning and do not add facts. Translate 'public records request' "
        "as 'demande d’accès à l’information' if it occurs. Return only the translated question.\n\n"
        + question
    ).content.strip()
    source_numbers = set(re.findall(r"\b\d{4}-\d+\b", question))
    query = re.sub(r"\b\d{4}-\d+\b", "", translation or question).strip() or question
    candidates = store.similarity_search_with_score(query, k=len(store.get(include=[])["ids"]))
    if source_numbers:
        matching = [
            (doc, distance) for doc, distance in candidates
            if source_numbers.intersection(re.findall(r"\b\d{4}-\d+\b", doc.metadata["title"]))
        ]
        candidates = matching or candidates

    # Frequent French words contribute less. Prefixes match common inflections.
    terms = search_terms(query)
    matches = [terms & search_terms(doc.page_content) for doc, _ in candidates]
    weights = {
        term: math.log1p(len(candidates) / (1 + sum(term in hit for hit in matches)))
        for term in terms
    }
    ranks = sorted(
        range(len(candidates)),
        key=lambda rank: candidates[rank][1] - 0.02 * sum(weights[term] for term in matches[rank]),
    )
    return [candidates[rank] for rank in ranks[:TOP_K]]


def search_terms(text):
    normalized = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(char for char in normalized if not unicodedata.combining(char))
    return {word[:5] for word in re.findall(r"[a-z]{4,}", plain)}


def answer_question(store, question):
    model = ChatOllama(model=CHAT_MODEL, base_url=BASE_URL, temperature=0, num_predict=320, num_ctx=4096)
    hits = retrieve(store, question)
    if not hits:
        return FALLBACK, hits, []
    context = "\n\n".join(
        f"[{number}] {doc.metadata['title']}, PDF page {doc.metadata['page']}\n{doc.page_content}"
        for number, (doc, _) in enumerate(hits, 1)
    )
    answer = model.invoke([
        ("system", PROMPT.format(fallback=FALLBACK)),
        ("human", f"Excerpts:\n{context}\n\nQuestion: {question}"),
    ]).content
    refs = list(dict.fromkeys(int(match) for match in re.findall(r"\[(\d+)\]", answer)))
    if FALLBACK.lower() in answer.lower() or not refs or any(ref < 1 or ref > len(hits) for ref in refs):
        return FALLBACK, hits, []
    return answer.strip().replace(chr(0x2014), ","), hits, refs
