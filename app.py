import os
import glob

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

st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📄",
    layout="wide"
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Please add it to the .env file.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_source" not in st.session_state:
    st.session_state.current_source = None

# ── LangChain components ──────────────────────────────────────

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

embedding_model = load_embedding_model()

def get_llm():
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=0
    )

# ── Helpers ──────────────────────────────────────────────────

def load_pdf_documents(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return documents

def load_url_documents(url):
    response = httpx.get(url, verify=False, follow_redirects=True, timeout=30)
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    clean_text = "\n".join(lines)
    return [Document(page_content=clean_text, metadata={"source": url})]

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    return chunks

def build_vectorstore(chunks, embeddings):
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

def build_qa_chain(vectorstore, llm):
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    prompt = PromptTemplate.from_template("""
You are a document question-answering assistant.
Answer the user's question using only the context provided from the document or webpage.
If the answer is not available in the context, say: "I could not find that information in the document."
Do not use outside knowledge. Keep the answer clear and concise.

Context:
{context}

Question:
{question}
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# ── UI ───────────────────────────────────────────────────────

st.title("📄 RAG Document Chatbot")
st.write("Choose a source to chat with — a PDF from the library or any webpage URL.")

pdf_files = sorted(glob.glob("pdf/*.pdf"))
pdf_names = [os.path.basename(f) for f in pdf_files]

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📂 From PDF Library")
    if pdf_names:
        selected_pdf = st.selectbox(
            "Select a document",
            options=pdf_names,
            index=0
        )
        load_pdf_btn = st.button("Load PDF", use_container_width=True)
    else:
        st.warning("No PDFs found in the `pdf/` folder. Add PDFs there to use this option.")
        load_pdf_btn = False
        selected_pdf = None

with col2:
    st.subheader("🌐 From a Webpage URL")
    url_input = st.text_input(
        "Paste a URL",
        placeholder="https://www.microsoft.com/investor/reports/ar24/index.html"
    )
    load_url_btn = st.button("Load URL", use_container_width=True)

st.divider()

# ── Load source and build QA chain ───────────────────────────

documents = None
source_label = None

if load_pdf_btn and selected_pdf:
    pdf_path = os.path.join("pdf", selected_pdf)
    with st.spinner(f"Reading {selected_pdf}..."):
        documents = load_pdf_documents(pdf_path)
    source_label = selected_pdf

    if st.session_state.current_source != source_label:
        st.session_state.messages = []
        st.session_state.current_source = source_label

elif load_url_btn and url_input.strip():
    with st.spinner("Fetching content from URL..."):
        try:
            documents = load_url_documents(url_input.strip())
            source_label = url_input.strip()
        except Exception as e:
            st.error(f"Failed to fetch URL: {e}")

    if source_label and st.session_state.current_source != source_label:
        st.session_state.messages = []
        st.session_state.current_source = source_label

elif st.session_state.current_source:
    source_label = st.session_state.current_source
    if source_label.startswith("http"):
        with st.spinner("Re-loading webpage..."):
            try:
                documents = load_url_documents(source_label)
            except Exception as e:
                st.error(f"Failed to reload URL: {e}")
    else:
        pdf_path = os.path.join("pdf", source_label)
        if os.path.exists(pdf_path):
            documents = load_pdf_documents(pdf_path)

# ── Build FAISS vectorstore and run QA chain ─────────────────

if documents:
    if not any(doc.page_content.strip() for doc in documents):
        st.error("No readable text found in this source.")
        st.stop()

    st.success(f"✅ Loaded: **{source_label}**")

    with st.spinner("Splitting and embedding document..."):
        chunks = split_documents(documents)
        vectorstore = build_vectorstore(chunks, embedding_model)

    llm = get_llm()
    qa_chain = build_qa_chain(vectorstore, llm)

    # Show chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("Ask a question about the document")

    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching the document..."):
                    answer = qa_chain.invoke(user_question).strip()

                if not answer:
                    st.error("The model returned an empty response.")
                    st.stop()

                st.markdown(answer)

        except Exception as error:
            st.error(
                "Unable to generate an answer. "
                "Please check your API key, model configuration, and internet connection."
            )
            st.exception(error)
            st.stop()

        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("👆 Select a PDF or enter a URL above and click Load to get started.")
