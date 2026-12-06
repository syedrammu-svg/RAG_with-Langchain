import os
import glob
import hashlib
import shutil

import streamlit as st
from dotenv import load_dotenv
import httpx
from bs4 import BeautifulSoup

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── Config ────────────────────────────────────────────────────

load_dotenv()
st.set_page_config(page_title="RAG Document Chatbot", page_icon="📄", layout="wide")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
INDEX_DIR    = ".faiss_cache"

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Please add it to the .env file.")
    st.stop()

for key, val in {"messages": [], "active_sources": [], "qa_chain": None}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Cached resources ──────────────────────────────────────────

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

@st.cache_resource
def get_llm():
    return ChatGroq(
        api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0,
        http_client=httpx.Client(verify=False),
    )

embeddings = get_embeddings()
llm        = get_llm()

# ── FAISS disk cache ──────────────────────────────────────────

def pdf_fingerprint():
    files = sorted(glob.glob("pdf/*.pdf"))
    sig   = "|".join(f"{os.path.basename(f)}:{os.path.getmtime(f)}" for f in files)
    return hashlib.sha256(sig.encode()).hexdigest()

def save_index(vs, fp):
    path = os.path.join(INDEX_DIR, fp)
    os.makedirs(path, exist_ok=True)
    vs.save_local(path)

def load_index(fp):
    path = os.path.join(INDEX_DIR, fp)
    if os.path.exists(os.path.join(path, "index.faiss")):
        return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return None

# ── Loaders ───────────────────────────────────────────────────

def load_pdfs():
    docs, names = [], []
    for path in sorted(glob.glob("pdf/*.pdf")):
        name  = os.path.basename(path)
        pages = PyPDFLoader(path).load()
        for p in pages:
            p.metadata["source"] = name
        docs.extend(pages)
        names.append(name)
    return docs, names

def load_url(url):
    resp = httpx.get(url, verify=False, follow_redirects=True, timeout=30)
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = "\n".join(l.strip() for l in soup.get_text("\n").splitlines() if l.strip())
    return [Document(page_content=text, metadata={"source": url})]

# ── RAG pipeline ──────────────────────────────────────────────

PROMPT = PromptTemplate.from_template("""
You are a document Q&A assistant with access to multiple sources.
Each context chunk is tagged with its source (PDF name or URL).
Answer using only the provided context. When comparing sources, say which source says what.
If the answer isn't in the context, say: "I could not find that information in the loaded sources."

Context:
{context}

Question:
{question}
""")

def make_chain(vs):
    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 15})
    fmt = lambda docs: "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source','Unknown')}]\n{d.page_content}" for d in docs
    )
    return (
        {"context": retriever | fmt, "question": RunnablePassthrough()}
        | PROMPT | llm | StrOutputParser()
    )

def build_and_store(docs, sources, fp=None):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks   = splitter.split_documents(docs)
    vs       = FAISS.from_documents(chunks, embeddings)
    if fp:
        save_index(vs, fp)
    st.session_state.qa_chain       = make_chain(vs)
    st.session_state.active_sources = sources
    st.session_state.messages       = []

def init_pdfs(force=False):
    fp  = pdf_fingerprint()
    vs  = None if force else load_index(fp)
    _, names = load_pdfs()
    if vs:
        st.session_state.qa_chain       = make_chain(vs)
        st.session_state.active_sources = names
        st.session_state.messages       = []
        return names, True
    docs, names = load_pdfs()
    build_and_store(docs, names, fp=fp)
    return names, False

# ── UI ────────────────────────────────────────────────────────

st.title("📄 RAG Document Chatbot")
st.write("All PDFs load automatically. Add a URL to compare with the PDFs.")

with st.sidebar:
    st.header("📚 Sources")

    pdf_names = [os.path.basename(f) for f in sorted(glob.glob("pdf/*.pdf"))]
    if pdf_names:
        for n in pdf_names:
            st.markdown(f"- `{n}`")
        reload_btn = st.button("🔄 Reload PDFs", use_container_width=True, type="primary")
    else:
        st.warning("No PDFs found in the `pdf/` folder.")
        reload_btn = False

    st.divider()

    url_input   = st.text_input("🌐 Add a Webpage URL", placeholder="https://example.com")
    add_url_btn = st.button("Add URL to Sources", use_container_width=True)

    st.divider()

    if st.button("🗑️ Clear All & Reset", use_container_width=True):
        st.session_state.update(messages=[], active_sources=[], qa_chain=None)
        st.rerun()

    if st.session_state.active_sources:
        st.subheader("✅ Active Sources")
        for src in st.session_state.active_sources:
            st.markdown(f"- `{src[:40]}{'...' if len(src) > 40 else ''}`")

# ── Auto-load on fresh start ──────────────────────────────────

if pdf_names and not st.session_state.qa_chain and not reload_btn:
    cached = load_index(pdf_fingerprint())
    msg    = "Loading from cache..." if cached else "First-time setup: building index (once only)..."
    with st.spinner(msg):
        names, from_cache = init_pdfs()
    label = "Loaded from cache" if from_cache else "Indexed and cached"
    st.success(f"✅ {label}: {', '.join(names)}")

# ── Reload PDFs button ────────────────────────────────────────

if reload_btn and pdf_names:
    fp = pdf_fingerprint()
    cache_path = os.path.join(INDEX_DIR, fp)
    if os.path.isdir(cache_path):
        shutil.rmtree(cache_path)
    with st.spinner("Re-indexing PDFs..."):
        names, _ = init_pdfs(force=True)
    st.success(f"✅ Re-indexed: {', '.join(names)}")

# ── Add URL ───────────────────────────────────────────────────

elif add_url_btn and url_input.strip():
    pdf_sources = [s for s in st.session_state.active_sources if not s.startswith("http")]
    if not pdf_sources:
        st.warning("PDFs are still loading. Please wait and try again.")
    elif url_input.strip() in st.session_state.active_sources:
        st.info("URL is already loaded.")
    else:
        with st.spinner("Fetching URL and merging into index..."):
            try:
                pdf_docs, _ = load_pdfs()
                url_docs    = load_url(url_input.strip())
                build_and_store(pdf_docs + url_docs, pdf_sources + [url_input.strip()])
                st.success(f"✅ Added: {url_input.strip()}")
            except Exception as e:
                st.error(f"Failed to fetch URL: {e}")

# ── Chat ──────────────────────────────────────────────────────

if st.session_state.qa_chain:
    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask a question across all loaded sources..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        try:
            with st.chat_message("assistant"), st.spinner("Thinking..."):
                answer = st.session_state.qa_chain.invoke(question).strip()
            if not answer:
                st.error("The model returned an empty response.")
                st.stop()
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            st.error("Unable to generate an answer. Check your API key and connection.")
            st.exception(e)
            st.stop()

else:
    st.info("⏳ Setting up... please wait.")
