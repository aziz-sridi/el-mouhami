"""Streamlit interface for the Tunisian Digital Law Assistant."""
import streamlit as st

from rag import CHAT_MODEL, EMBED_MODEL, answer_question, load_pages, open_index, split_pages

st.set_page_config(page_title="El Mouhami", initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner="Loading and indexing the local PDFs...")
def prepare():
    pages = load_pages()
    chunks = split_pages(pages)
    store = open_index(chunks)
    sample = store.get(ids=[chunks[0].metadata["chunk_id"]], include=["embeddings"])
    return pages, chunks, store, len(sample["embeddings"][0])


def show_answer(answer, hits, refs):
    with st.chat_message("assistant"):
        st.markdown(answer)
        if refs:
            with st.expander(f"Sources ({len(refs)})"):
                for ref in refs:
                    doc, _ = hits[ref - 1]
                    meta = doc.metadata
                    st.markdown(f"[**{ref}. {meta['title']}**, PDF page {meta['page']}]({meta['url']}#page={meta['page']})")
        with st.expander("Retrieved passages"):
            for number, (doc, distance) in enumerate(hits, 1):
                meta = doc.metadata
                st.markdown(f"**{number}. {meta['title']} | PDF page {meta['page']}**")
                st.caption(f"{meta['chunk_id']} | Cosine distance {distance:.3f}")
                st.code(doc.page_content, language=None, wrap_lines=True)


st.title("El Mouhami")
st.caption("Tunisian digital law assistant")
try:
    pages, chunks, store, dimensions = prepare()
except Exception as error:
    st.error(f"Unable to prepare the corpus. Check that Ollama is running and the models are installed. {error}")
    st.stop()

history = st.session_state.setdefault("history", [])
with st.sidebar:
    if st.button("New chat", disabled=not history, width="stretch"):
        history.clear()
        st.rerun()

with st.sidebar.expander("Corpus and index"):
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

question = (st.chat_input("Ask about Tunisian digital law") or "").strip()
if not history and not question:
    with st.chat_message("assistant"):
        st.write(
            "Ask me in English about access to public information, personal data, "
            "or cybersecurity in Tunisia. I’ll link to the legal texts I use."
        )
        st.caption("Try asking how long a public body has to respond to an information request.")

for previous_question, answer, hits, refs in history:
    with st.chat_message("user"):
        st.write(previous_question)
    show_answer(answer, hits, refs)

if question:
    with st.chat_message("user"):
        st.write(question)
    try:
        with st.spinner("Searching the legal texts…"):
            answer, hits, refs = answer_question(store, question)
    except Exception as error:
        st.error(f"Ollama could not answer the question. {error}")
    else:
        history.append((question, answer, hits, refs))
        show_answer(answer, hits, refs)
