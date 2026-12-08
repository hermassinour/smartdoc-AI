"""Run with: streamlit run app.py"""
import hashlib
import json
from pathlib import Path

import streamlit as st

from smartdoc.config import (EMBEDDING_MODEL, MAX_UPLOAD_MB, OCR_LANG, OLLAMA_BASE_URL,
                             OLLAMA_MODEL, TESSERACT_CMD, prepare_dirs)
from smartdoc.extraction import SUPPORTED_EXTENSIONS, extract_document
from smartdoc.chunking import chunk_pages
from smartdoc.storage import (initialize, add_document, chat_history, save_message,
                              list_documents, delete_document, clear_history, document_by_hash)
from smartdoc.ai import EmbeddingService, search, answer_question, summarize_document, compare_documents

st.set_page_config(page_title="SmartDoc AI", page_icon="📚", layout="wide", initial_sidebar_state="expanded")
prepare_dirs()
initialize()

st.markdown("""<style>
.block-container {padding-top: 1.6rem; max-width: 1280px}
.hero {border:1px solid #304463; border-radius:18px; padding:24px 28px;
       background:linear-gradient(120deg,#1d3055,#101b2b); margin-bottom:18px}
.hero h1 {margin:0;font-size:2.1rem;letter-spacing:-0.04em}
.hero p {margin:9px 0 0;color:#b5c7de}
.smallnote {color:#92a8c3;font-size:.83rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading multilingual embedding model (first run may download it)...")
def get_embedder():
    return EmbeddingService(EMBEDDING_MODEL)


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📎 View {len(sources)} source excerpts / citations", expanded=False):
        for idx, source in enumerate(sources, 1):
            st.markdown(f"**[S{idx}] {source['filename']} — page {source['page']}**")
            if "score" in source:
                st.caption(f"Semantic similarity: {source['score']:.2f} (not a probability)")
            st.write(source["text"])
            if idx < len(sources):
                st.divider()


def export_markdown(history):
    return "# SmartDoc AI — Chat export\n\n" + "\n\n".join(
        f"## {'You' if m['role'] == 'user' else 'SmartDoc AI'}\n\n{m['content']}"
        for m in history
    )


st.markdown("""<div class="hero"><h1>📚 SmartDoc AI</h1>
<p>Ask your documents. Find evidence. Understand faster. · Local LLM + semantic search + OCR</p></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Workspace")
    model = st.text_input("Ollama chat model", value=OLLAMA_MODEL,
                          help="Run `ollama pull qwen2.5:3b` in a terminal for the default model")
    url = st.text_input("Ollama URL", value=OLLAMA_BASE_URL)
    top_k = st.slider("Search excerpts", min_value=2, max_value=10, value=5)
    ocr_enabled = st.toggle("OCR for scanned PDF pages", value=True)
    st.caption("OCR requires the Tesseract executable and language packs.")
    st.divider()
    st.subheader("Your documents")
    documents = list_documents()
    st.metric("Indexed documents", len(documents))
    for item in documents:
        st.caption(f"📄 {item['filename']} · {item['page_count']} page(s) · {item['chunk_count']} chunks" +
                   (f" · OCR {item['ocr_pages']}" if item['ocr_pages'] else ""))
    st.divider()
    st.caption("Files, embeddings and chat history remain in the local ./data folder. Your chat prompts go to the configured Ollama endpoint.")

upload_tab, chat_tab, summary_tab, manage_tab = st.tabs(
    ["📥 Import & OCR", "💬 Ask questions", "🧠 Summarize & compare", "🗂️ Manage & export"]
)

with upload_tab:
    st.subheader("Import documents")
    st.write("Supported: **PDF, DOCX, TXT, Markdown, PNG, JPG, WEBP**. Scanned PDF pages and images can be read with OCR.")
    uploads = st.file_uploader("Choose one or more documents", type=[s[1:] for s in sorted(SUPPORTED_EXTENSIONS)],
                               accept_multiple_files=True)
    a, b = st.columns(2)
    with a:
        chunk_size = st.select_slider("Chunk length (characters)", options=[500, 700, 900, 1200, 1500], value=900)
    with b:
        overlap = st.select_slider("Overlap (characters)", options=[0, 100, 150, 200, 250], value=150)
    if st.button("✨ Scan & index documents", type="primary", disabled=not uploads):
        valid = []
        for file in uploads or []:
            data = file.getvalue()
            if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"{file.name}: exceeds {MAX_UPLOAD_MB} MB limit")
            elif not data:
                st.warning(f"{file.name}: empty file")
            else:
                valid.append((file.name, data))
        if valid:
            with st.status("Processing documents", expanded=True) as status:
                embedder = None
                count = 0
                for filename, data in valid:
                    try:
                        existing = document_by_hash(hashlib.sha256(data).hexdigest())
                        if existing:
                            st.info(f"{filename}: identical file already indexed as {existing['filename']}")
                            continue
                        pages = extract_document(filename, data, ocr_enabled, OCR_LANG, TESSERACT_CMD)
                        if not pages:
                            st.warning(f"{filename}: no readable text found. Enable/configure OCR for scanned documents.")
                            continue
                        chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
                        if embedder is None:
                            embedder = get_embedder()
                        vectors = embedder.encode([chunk.text for chunk in chunks])
                        _, created = add_document(filename, data, pages, chunks, vectors, embedder.model_name)
                        if created:
                            count += 1
                            st.success(f"{filename}: {len(pages)} page(s), {len(chunks)} chunks, {sum(p.ocr_used for p in pages)} OCR page(s)")
                    except Exception as exc:
                        st.error(f"{filename}: {exc}")
                status.update(label=f"Complete — {count} new document(s) indexed", state="complete")
            if count:
                st.info("Go to **Ask questions** to search your indexed documents.")

with chat_tab:
    st.subheader("Chat with your documents")
    documents = list_documents()
    doc_options = {doc["id"]: doc["filename"] for doc in documents}
    selected = st.multiselect("Search these documents", options=list(doc_options),
                              default=list(doc_options), format_func=lambda d: doc_options[d], key="chat_selected")
    history = chat_history()
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message["sources"])
    question = st.chat_input("Ask a question about your selected documents...")
    if question:
        if not selected:
            st.warning("Import and select at least one document first.")
        else:
            save_message("user", question)
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Retrieving evidence and asking the LLM..."):
                        sources = search(question, selected, get_embedder(), top_k)
                        answer = answer_question(question, sources, model, url)
                    st.markdown(answer)
                    render_sources(sources)
                    save_message("assistant", answer, sources)
                except Exception as exc:
                    st.error(str(exc))

with summary_tab:
    st.subheader("Document intelligence")
    documents = list_documents()
    doc_options = {doc["id"]: doc["filename"] for doc in documents}
    if not doc_options:
        st.info("Import documents first.")
    else:
        left, right = st.columns(2)
        with left:
            st.markdown("#### ✍️ Full document summary")
            chosen = st.selectbox("Document to summarize", options=list(doc_options), format_func=lambda x: doc_options[x])
            st.caption("Hierarchical summarization processes the complete indexed text. Long documents may take time on local hardware.")
            if st.button("Generate summary", type="primary"):
                try:
                    progress = st.progress(0)
                    with st.spinner("Summarizing..."):
                        report = summarize_document(chosen, model, url, progress.progress)
                    st.markdown(report)
                    st.download_button("Download summary (.md)", report.encode("utf-8"),
                                       file_name="smartdoc-summary.md", mime="text/markdown")
                except Exception as exc:
                    st.error(str(exc))
        with right:
            st.markdown("#### ⚖️ Compare documents")
            pair = st.multiselect("Choose at least two documents", list(doc_options),
                                  format_func=lambda x: doc_options[x], key="compare_selected")
            st.caption("The comparison samples beginning, middle and end passages from each document.")
            if st.button("Compare selected", disabled=len(pair) < 2):
                try:
                    with st.spinner("Comparing excerpts..."):
                        result, sources = compare_documents(pair, None, model, url)
                    st.markdown(result)
                    render_sources(sources)
                except Exception as exc:
                    st.error(str(exc))

with manage_tab:
    st.subheader("Document management")
    documents = list_documents()
    if documents:
        for doc in documents:
            with st.expander(f"📄 {doc['filename']} · {doc['page_count']} page(s)"):
                st.write(f"**Indexed:** {doc['created_at']}  |  **Chunks:** {doc['chunk_count']}  |  **OCR pages:** {doc['ocr_pages']}")
                st.code(doc["id"], language=None)
                if st.button("🗑️ Delete document and its index", key=f"delete-{doc['id']}"):
                    delete_document(doc["id"])
                    st.rerun()
    else:
        st.info("Your workspace has no documents.")
    st.divider()
    st.markdown("#### Chat history")
    history = chat_history()
    st.write(f"{len(history)} stored messages")
    if history:
        st.download_button("⬇️ Export chat (Markdown)", data=export_markdown(history),
                           file_name="smartdoc-chat.md", mime="text/markdown")
        st.download_button("⬇️ Export chat (JSON)", data=json.dumps(history, ensure_ascii=False, indent=2),
                           file_name="smartdoc-chat.json", mime="application/json")
        if st.button("Clear chat history"):
            clear_history()
            st.rerun()

st.caption("SmartDoc AI · Educational RAG project · AI output can be inaccurate; verify citations against the original file.")
