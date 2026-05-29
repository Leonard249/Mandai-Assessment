import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Config 
NOTES_FOLDER_PATH = "./notes"
CHROMA_DB_PATH = "./chroma_db_notes"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3:8b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 10

# Step 1: Load & Chunk PDFs  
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

    # Prepend source path to each chunk so the model can cite it
    for chunk in chunks:
        source = chunk.metadata.get("source", "Unknown file")
        chunk.page_content = f"[Source: {source}]\n\n{chunk.page_content}"

    print(f"[RAG] Loaded {len(raw_documents)} pages → {len(chunks)} chunks.")
    return chunks


# Step 2: Embed & Store in ChromaDB 
def build_vectorstore(chunks: list) -> Chroma:
    """Embed chunks using HuggingFace and persist in ChromaDB."""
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


# Step 3: Build the Full RAG Chain 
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

    prompt_template = """You are a helpful study assistant. \
Answer the question based ONLY on the following context taken from the student's notes.
The context includes a [Source: ...] tag showing which file and module the notes came from.

Context:
{context}

Question: {question}

Instructions:
- Answer in a clear, structured way using bullet points or numbered steps where appropriate.
- Always mention which file or module the information came from.
- If the answer cannot be found in the context, respond with:
  "I don't have notes on this topic. Please check your lecture slides directly."
- Do NOT make up information that is not in the context.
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