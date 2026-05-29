import streamlit as st
from main import build_rag_chain

CHROMA_DB_PATH = "./chroma_db_notes"

# Page Config 
st.set_page_config(
    page_title="My Notes Study Bot",
    page_icon="📚",
    layout="centered",
)

st.title("📚 My Notes Study Bot")
st.markdown(
    "Powered by **Llama3:8b** · **HuggingFace Embeddings** · **ChromaDB**  \n"
    "Ask anything about your uploaded module notes."
)
st.divider()

# Session State Init 
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "load_error" not in st.session_state:
    st.session_state.load_error = None

# Load RAG Chain (once per session) 
if st.session_state.rag_chain is None and st.session_state.load_error is None:
    with st.spinner("📂 Loading your notes and building the knowledge base..."):
        try:
            st.session_state.rag_chain = build_rag_chain()
            st.success("✅ Notes loaded! Start asking questions below.")
        except (FileNotFoundError, ValueError) as e:
            st.session_state.load_error = str(e)

#  Show Error if Notes Not Found 
if st.session_state.load_error:
    st.error(f"⚠️ {st.session_state.load_error}")
    st.info("📁 Add your PDF files to the `./notes/` folder, then refresh the page.")
    st.stop()

# Sidebar 
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown(
        "This chatbot answers questions **only** from your uploaded PDF notes.  \n\n"
        "**Model:** `llama3:8b` (Ollama)  \n"
        "**Embeddings:** `all-MiniLM-L6-v2`  \n"
        "**Vector DB:** ChromaDB  \n"
        "**Chunks retrieved:** Top 10"
    )
    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Render Chat History 
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input 
if prompt := st.chat_input("Ask a question about your modules..."):
    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate and show assistant response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching your notes..."):
            try:
                response = st.session_state.rag_chain.invoke(prompt)
            except Exception as e:
                response = (
                    f"⚠️ An error occurred while generating the response:\n\n`{e}`\n\n"
                    "Please ensure **Ollama** is running with `ollama serve`."
                )
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
    
# flag/ sidebar button to rebuild vector store if new pdfs are added
if st.button("🔄 Rebuild Knowledge Base"):
    import shutil
    shutil.rmtree(CHROMA_DB_PATH, ignore_errors=True)
    st.session_state.rag_chain = None
    st.session_state.load_error = None
    st.rerun()