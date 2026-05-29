# Chat Transcript with Gemini

---

**User:** Hi! I'm building a RAG chatbot for a technical assessment. Before we start coding, I want to understand my options. Can you give me 3-4 different tech stack combinations for a RAG approach, comparing their tradeoffs around cost, complexity, and local vs cloud dependency?

**Gemini:** Great question to start with — understanding your options before committing to a stack is the right move. Here are four common approaches:

**Option 1 — Fully Cloud (Google Ecosystem)**

- LLM: `gemini-2.5-flash` via Google GenAI
- Embeddings: `text-embedding-004` via Google GenAI
- Vector DB: ChromaDB (local) or Pinecone (cloud)
- UI: Streamlit

_Tradeoffs:_ Fastest to get running, best model quality, but requires an API key, incurs costs at scale, and breaks if you hit rate limits during development.

**Option 2 — Fully Local (Offline)**

- LLM: Ollama (e.g. `llama3:8b`) running locally
- Embeddings: HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
- Vector DB: ChromaDB (local)
- UI: Streamlit

_Tradeoffs:_ Zero cost, no API keys, works offline, full data privacy. Slower inference than cloud models and requires a capable local machine. Ideal for development and sensitive data.

**Option 3 — Hybrid (Local Embeddings, Cloud LLM)**

- LLM: OpenAI `gpt-4o-mini`
- Embeddings: HuggingFace `all-MiniLM-L6-v2`
- Vector DB: ChromaDB
- UI: Streamlit

_Tradeoffs:_ Saves on embedding costs (which add up at scale) while keeping generation quality high. Still requires an OpenAI API key and has cloud dependency for the final answer step.

**Option 4 — Managed / Enterprise**

- LLM: OpenAI or Anthropic via API
- Embeddings: OpenAI `text-embedding-3-small`
- Vector DB: Pinecone or Weaviate (cloud-hosted)
- UI: Streamlit or a custom frontend

_Tradeoffs:_ Most production-ready and scalable, but highest cost and complexity. Overkill for a single-user assessment project.

---

**User:** Based on those options, I want to go fully local — no API keys, no cloud costs, and no rate limit issues during development. I'll use **Ollama with Llama3:8b** for the LLM, **HuggingFace `all-MiniLM-L6-v2`** for embeddings, and **ChromaDB** for the vector store, with **Streamlit** for the UI. I'm choosing local embeddings specifically because they're free to run repeatedly during testing and don't require any credentials. Let's build with that stack.

**Gemini:** That's a well-reasoned choice. A fully local stack is actually ideal for an assessment — it's reproducible, cost-free, and demonstrates you can work without relying on managed services. Let's build it out iteratively:

1. Document loading & chunking
2. Vector storage & embedding creation
3. RAG chain construction
4. Streamlit UI integration

---

**User:** Let's start with Step 1. I'm building a study notes assistant — the source documents will be PDFs inside a `./notes/` folder. Write me the document loading and chunking logic. Before you pick chunk parameters, explain what happens if I chunk too aggressively versus too conservatively for a study notes use case, so I can make an informed decision on the numbers.

**Gemini:** Good instinct to think about this before picking numbers — chunk size has a real impact on retrieval quality.

**Too small (e.g. chunk_size=200):** Each chunk covers very little text. Retrieval becomes precise but brittle — a chunk might contain a definition but not the explanation that follows it. Answers feel incomplete because the context window gets filled with fragments rather than coherent ideas.

**Too large (e.g. chunk_size=2000):** Each chunk covers more ground, so answers are richer, but you retrieve fewer distinct chunks for a given `k`. If a large chunk is only partially relevant, the irrelevant portion still gets injected into the prompt and can confuse the model.

**For study notes specifically:** Notes tend to be dense and concept-heavy, so you want chunks large enough to capture a full concept with its explanation — `chunk_size=1000` with `chunk_overlap=200` is a reasonable balance. The overlap ensures that concepts explained across a chunk boundary aren't split and lost.

Here is the implementation:

```python
import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

NOTES_FOLDER_PATH = "./notes"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def load_and_chunk_documents() -> list:
    """Load all PDFs from the notes folder and split into chunks."""
    if not os.path.exists(NOTES_FOLDER_PATH):
        raise FileNotFoundError(
            f"Notes folder '{NOTES_FOLDER_PATH}' not found. "
            "Please create it and add your PDF files."
        )

    loader = DirectoryLoader(
        NOTES_FOLDER_PATH,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        silent_errors=True,
    )
    raw_documents = loader.load()

    if not raw_documents:
        raise ValueError(
            f"No PDFs found in '{NOTES_FOLDER_PATH}'. "
            "Please add at least one PDF file."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(raw_documents)
    print(f"[RAG] Loaded {len(raw_documents)} pages → {len(chunks)} chunks.")
    return chunks
```

---

**User:** Good. One thing I want the chatbot to do is tell the user which file an answer came from, so they can go back to the source material. What's the best way to handle source citation — should I prepend the filename to the chunk content, or keep it in the metadata and inject it at the prompt level?

**Gemini:** This is an important design decision and the two approaches have a meaningful difference:

**Prepending to chunk content:**

```python
chunk.page_content = f"[Source: {source}]\n\n{chunk.page_content}"
```

Simple to implement, but the filepath string gets embedded as part of the semantic vector. For short chunks, a long path like `./notes/module3_databases.pdf` can meaningfully distort the embedding away from the actual topic content.

**Keeping source in metadata and injecting at prompt level:**

```python
# Metadata is already populated by PyPDFLoader as chunk.metadata["source"]
# Reference it in the prompt via the retrieved document's metadata
```

This keeps the embedding clean and purely semantic. You then access `doc.metadata["source"]` when formatting the context block in your prompt. It's slightly more work but architecturally cleaner.

For a study assistant where retrieval accuracy matters, metadata injection is the better choice.

---

**User:** Understood — I'll keep the source in metadata and reference it in the prompt. Now let's move to Step 2. Write the vector store logic using HuggingFace embeddings and ChromaDB. Also, I want to make sure it doesn't re-embed everything from scratch every time the app launches — it should check if a store already exists and load it if so.

**Gemini:** Correct to flag that upfront — rebuilding on every launch defeats the purpose of persistence and makes the app slow. Here is the implementation with that guard in place:

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DB_PATH = "./chroma_db_notes"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def build_vectorstore(chunks: list = None) -> Chroma:
    """Load existing ChromaDB if available, otherwise embed and persist chunks."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH):
        print("[RAG] Existing vector store found. Loading from disk...")
        return Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings,
        )

    print("[RAG] No existing vector store found. Building from documents...")
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
    )
```

---

**User:** Now Step 3 — the RAG chain. Before you write the prompt template, give me a first draft and I'll review it. I want the model to answer strictly from context, cite the source file, use structured formatting, and give a specific fallback message if the answer isn't in the notes.

**Gemini:** Here is a first draft of the prompt template:

```
You are a helpful study assistant.
Answer the question based only on the provided context.

Context:
{context}

Question: {question}

If you don't know the answer, say "I don't know."
```

---

**User:** That fallback is too vague — "I don't know" gives the student no direction. Change it to tell them to check their lecture slides directly. Also the instructions need to explicitly enforce bullet points or numbered steps, and the model needs to be told to mention the source file in its answer. Move the instructions block above the context so the model sees its constraints before it reads the material.

**Gemini:** You're right on all three points. Here is the revised prompt:

```
You are a helpful study assistant.
Answer the question based ONLY on the following context taken from the student's notes.
The context includes a [Source: ...] tag showing which file and module the notes came from.

Instructions:
- Answer in a clear, structured way using bullet points or numbered steps where appropriate.
- Always mention which file or module the information came from.
- If the answer cannot be found in the context, respond with:
  "I don't have notes on this topic. Please check your lecture slides directly."
- Do NOT make up information that is not in the context.

Context:
{context}

Question: {question}
```

Here is the full chain construction:

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

LLM_MODEL = "llama3:8b"
TOP_K_RESULTS = 10

def build_rag_chain():
    """
    Orchestrates the full pipeline:
    PDF notes → chunks → embeddings → ChromaDB → retriever → LLM chain.
    Returns a LangChain runnable chain ready for .invoke(question).
    """
    embeddings_exist = os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH)
    chunks = None if embeddings_exist else load_and_chunk_documents()
    vectorstore = build_vectorstore(chunks)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})

    prompt_template = """You are a helpful study assistant.
Answer the question based ONLY on the following context taken from the student's notes.
The context includes a [Source: ...] tag showing which file and module the notes came from.

Instructions:
- Answer in a clear, structured way using bullet points or numbered steps where appropriate.
- Always mention which file or module the information came from.
- If the answer cannot be found in the context, respond with:
  "I don't have notes on this topic. Please check your lecture slides directly."
- Do NOT make up information that is not in the context.

Context:
{context}

Question: {question}
"""

    prompt = ChatPromptTemplate.from_template(prompt_template)
    model = ChatOllama(model=LLM_MODEL)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )

    print("[RAG] Chain ready.")
    return chain
```

---

**User:** Why did I set `TOP_K_RESULTS = 10` instead of the default `k=3`? I want to make sure that's a justified decision for this use case before I finalise it.

**Gemini:** It is justified for your specific use case. The default `k=3` is a general-purpose starting point suited for narrow factual queries against a single well-structured document. For a study notes assistant the situation is different:

- Notes are spread across multiple PDF files covering different modules, so a low `k` risks missing a relevant chunk simply because it came from a different file than the top result.
- Study questions are often broad ("explain X", "what are the steps for Y") and benefit from pulling in more context rather than less.
- `all-MiniLM-L6-v2` is a lightweight embedding model — casting a wider net with `k=10` compensates for cases where the semantic similarity scores are close together and a strict cutoff at 3 would exclude genuinely useful chunks.

The tradeoff is a slightly larger context window injected into the prompt, but for `llama3:8b` that is not a concern at this scale.

---

**User:** Good. Now write the Streamlit `app.py`. It needs to initialise the RAG chain once per session, show a clear error if the notes folder is missing, have a sidebar with model info and a button to clear chat history, and handle the case where Ollama isn't running.

**Gemini:** Here is the complete `app.py`:

```python
import streamlit as st
from main import build_rag_chain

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

# Load RAG Chain once per session
if st.session_state.rag_chain is None and st.session_state.load_error is None:
    with st.spinner("📂 Loading your notes and building the knowledge base..."):
        try:
            st.session_state.rag_chain = build_rag_chain()
            st.success("✅ Notes loaded! Start asking questions below.")
        except (FileNotFoundError, ValueError) as e:
            st.session_state.load_error = str(e)

# Show error if notes not found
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
    if st.button("🔄 Rebuild Knowledge Base"):
        import shutil
        shutil.rmtree("./chroma_db_notes", ignore_errors=True)
        st.session_state.rag_chain = None
        st.session_state.load_error = None
        st.rerun()

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your modules..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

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
```

---

**User:** The app is working end-to-end. One last thing — I want to add a rebuild button to the sidebar so that when I add new PDFs to the notes folder, I can force a fresh re-embedding without restarting the app manually. Is that already handled?

**Gemini:** Yes — I included a **Rebuild Knowledge Base** button in the sidebar of the `app.py` above. It deletes the existing `./chroma_db_notes` directory using `shutil.rmtree`, then resets both `rag_chain` and `load_error` in session state before calling `st.rerun()`. On the next render, `build_rag_chain()` will find no existing store and rebuild from scratch using the updated contents of `./notes/`. No manual restart needed.

---

**User:** Great. The full application is working as expected — document loading, persistent vector storage, retrieval, and the Streamlit UI all behave correctly. Thanks for walking through this with me.

**Gemini:** Glad it all came together. You made several strong architectural calls throughout — going fully local to avoid API dependencies, catching the persistence issue early, tightening the prompt structure, and justifying the `k=10` retrieval depth for your use case. Good luck with the submission.
