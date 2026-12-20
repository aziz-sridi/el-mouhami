"""Streamlit interface for the Tunisian Digital Law Assistant."""
import streamlit as st

from rag import CHAT_MODEL, EMBED_MODEL, answer_question, load_pages, open_index, split_pages

st.set_page_config(page_title="Tunisian Digital Law Assistant", layout="wide")


@st.cache_resource(show_spinner="Loading and indexing the local PDFs...")
def prepare():
    pages = load_pages()
    chunks = split_pages(pages)
    store = open_index(chunks)
    sample = store.get(ids=[chunks[0].metadata["chunk_id"]], include=["embeddings"])
    return pages, chunks, store, len(sample["embeddings"][0])


def show_exchange(question, answer, hits, refs):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.markdown(answer)
        if refs:
            st.markdown("**Sources**")
        for ref in refs:
            doc, _ = hits[ref - 1]
            meta = doc.metadata
            st.markdown(f"[**{ref}. {meta['title']}**, PDF page {meta['page']}]({meta['url']})")
        with st.expander("Retrieved passages"):
            cols = st.columns(2)
            for number, (doc, distance) in enumerate(hits, 1):
                meta = doc.metadata
                with cols[(number - 1) % 2]:
                    st.markdown(f"**{number}. {meta['title']} | PDF page {meta['page']}**")
                    st.caption(f"{meta['chunk_id']} | Cosine distance {distance:.3f}")
                    st.code(doc.page_content, language=None, wrap_lines=True)


st.title("Tunisian Digital Law Assistant")
st.caption("Ask in English about the included French legal texts.")
try:
    pages, chunks, store, dimensions = prepare()
except Exception as error:
    st.error(f"Unable to prepare the corpus. Check that Ollama is running and the models are installed. {error}")
    st.stop()

chat, diagnostics = st.tabs(["Ask a question", "Corpus and index"])
with diagnostics:
    counts = {}
    for page in pages:
        name = page.metadata["title"]
        counts[name] = counts.get(name, 0) + 1
    with st.container(key="loaded-pdfs"):
        st.subheader("Loaded PDFs")
        st.markdown("\n".join(f"- {name} ({count} pages)" for name, count in counts.items()))
    with st.container(key="preprocessed-page"):
        st.subheader("Preprocessed page")
        st.caption(f"{pages[0].metadata['title']} | PDF page {pages[0].metadata['page']}")
        st.code(pages[0].page_content[:1000], language=None, wrap_lines=True)
    with st.container(key="sample-chunks"):
        st.subheader("Sample chunks")
        cols = st.columns(2)
        for col, chunk in zip(cols, chunks[:2]):
            with col:
                st.caption(chunk.metadata["chunk_id"])
                st.code(chunk.page_content, language=None, wrap_lines=True)
    with st.container(key="chroma-index"):
        st.subheader("Chroma index")
        st.write(f"{len(store.get(include=[])['ids'])} vectors | {dimensions} dimensions | cosine HNSW")
        st.caption(f"Embeddings: {EMBED_MODEL} | Chat: {CHAT_MODEL}")

with chat:
    history = st.session_state.setdefault("history", [])
    for exchange in history:
        show_exchange(*exchange)
    question = st.chat_input("Ask about Tunisian digital law")
    if question and question.strip():
        try:
            with st.spinner("Searching the corpus and generating an answer..."):
                answer, hits, refs = answer_question(store, question.strip())
        except Exception as error:
            st.error(f"Ollama could not answer the question. {error}")
        else:
            exchange = (question.strip(), answer, hits, refs)
            history.append(exchange)
            show_exchange(*exchange)
