# Tunisian Digital Law Assistant

Ask questions in English about five French Tunisian legal texts covering access to public information, personal data, cybersecurity, and electronic publication. The Streamlit app shows the answer, its cited PDFs and pages, and the top four passages retrieved for each question.

## Run locally

Install Python 3.10 or newer and [Ollama](https://ollama.com/). Start Ollama locally, then run:

```powershell
ollama pull nomic-embed-text
ollama pull gemma3n:e4b
ollama pull gemma3:4b
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` in the last two commands. If Ollama is not listening on its default port, set `OLLAMA_HOST` to the local URL before launching Streamlit. Package and model downloads require internet access. Embedding, retrieval, and generation run locally.

The first launch indexes the PDFs in `.chroma/`. Later launches reuse the index for the same corpus and split settings. Gemma 3 translates the query into French. Retrieval ranks Chroma results using cosine distance and French term overlap, and Gemma 3n answers from the selected excerpts. The **Corpus and index** section in the sidebar shows the input documents, preprocessed text, sample chunks, and vector count. The chat retains previous exchanges for the current session. Use **New chat** in the sidebar to clear them.

## Implementation

| Stage | Code |
|---|---|
| Loading, parsing, preprocessing | `rag.py`, `load_pages` |
| Chunking and metadata | `rag.py`, `split_pages` |
| Embedding, indexing, storage | `rag.py`, `open_index` |
| Query translation and retrieval | `rag.py`, `retrieve` |
| Context augmentation and answer generation | `rag.py`, `answer_question` |
| User interface and session history | `app.py` |

The five source PDFs are in `corpus/`, with original download URLs in `corpus/sources.json`. Citations use physical PDF page numbers. The corpus covers the included texts and the assistant is a tool for locating and summarizing passages.
