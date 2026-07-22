import os
import tempfile
import time
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

try:
    from langchain_classic.chains import create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
except ModuleNotFoundError:
    from langchain.chains import create_retrieval_chain
    from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate

# Page Configuration
st.set_page_config(
    page_title="Document AI - Smart PDF RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for Modern Aesthetic UI
st.markdown("""
<style>
    /* Main Background and Card Styling */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
        color: #f8fafc;
    }
    .stCard {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 1rem;
    }
    
    /* Header Styling */
    .title-gradient {
        background: linear-gradient(90deg, #60a5fa, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.6rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }
    
    /* Status Badges */
    .badge-success {
        background-color: rgba(34, 197, 94, 0.2);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.4);
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
    }
    .badge-info {
        background-color: rgba(59, 130, 246, 0.2);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.4);
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None
if "doc_chunks_count" not in st.session_state:
    st.session_state.doc_chunks_count = 0

# Sidebar Configuration
with st.sidebar:
    st.image("https://img.icons8.com/isometric-folders/100/brain.png", width=64)
    st.title("⚙️ Control Panel")
    
    # Model Provider Selection
    provider = st.selectbox(
        "Select LLM Provider",
        options=["Groq (Free Llama 3 - Recommended)", "Google Gemini", "OpenAI"],
        help="Choose your preferred AI platform"
    )
    
    embed_choice = "FastEmbed (Local CPU - Zero 404 Errors)"
    auto_fallback = False

    if "Groq" in provider:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get your 100% free Groq API key at https://console.groq.com/keys"
        )
        model_name = st.selectbox("Groq Model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"])
        st.info("💡 **Groq API**: 100% free with massive limits (14,400 req/day). Zero credit card required!")
    
    elif provider == "OpenAI":
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Enter your OpenAI API key (starts with sk-)"
        )
        model_name = st.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"])
    
    else:  # Google Gemini
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIzaSy...",
            help="Enter your Google AI Studio API key"
        )
        model_name = st.selectbox("Gemini Model", ["gemini-1.5-flash", "gemini-1.5-flash-8b", "gemini-2.0-flash-lite", "gemini-1.5-pro", "gemini-2.0-flash"])
        embed_choice = st.selectbox(
            "Embedding Engine",
            options=[
                "FastEmbed (Local CPU - Zero 404 Errors)",
                "Google AI Remote (text-embedding-004)",
                "Google AI Remote (embedding-001)"
            ],
            index=0,
            help="FastEmbed runs locally with 100% reliability."
        )
        auto_fallback = st.checkbox("Auto-try alternative models on 429/404", value=False)
    
    st.divider()
    st.subheader("✂️ Chunking Options")
    chunk_size = st.slider("Chunk Size (characters)", min_value=200, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=500, value=200, step=50)
    
    if st.button("🗑️ Clear Chat & Index", use_container_width=True):
        st.session_state.messages = []
        st.session_state.vector_store = None
        st.session_state.processed_file = None
        st.session_state.doc_chunks_count = 0
        st.rerun()

# Main Application Layout
st.markdown('<h1 class="title-gradient">Document AI Assistant</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload any PDF document, chunk and index into ChromaDB, and interact using RAG.</p>', unsafe_allow_html=True)

# Main Grid Layout: Document Processing (Left Column) | Chat System (Right Column)
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("📥 Document Ingestion")
    uploaded_file = st.file_uploader("Drag and drop your PDF here", type=["pdf"])
    
    if uploaded_file and api_key:
        file_identifier = f"{uploaded_file.name}_{uploaded_file.size}_{provider}_{embed_choice}_{chunk_size}_{chunk_overlap}"
        
        if st.session_state.processed_file != file_identifier:
            with st.spinner("Processing PDF, creating chunks, and indexing into ChromaDB..."):
                try:
                    # 1. Save uploaded file to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    # 2. Load PDF with PyPDFLoader
                    loader = PyPDFLoader(tmp_path)
                    documents = loader.load()
                    os.unlink(tmp_path)  # Clean up temp file

                    # 3. Text Splitting
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        length_function=len
                    )
                    chunks = text_splitter.split_documents(documents)
                    st.session_state.doc_chunks_count = len(chunks)

                    # 4. Initialize Embeddings & Chroma DB
                    if provider == "OpenAI":
                        embeddings = OpenAIEmbeddings(openai_api_key=api_key)
                    elif "FastEmbed" in embed_choice:
                        embeddings = FastEmbedEmbeddings()
                    else:
                        target_model = "text-embedding-004" if "text-embedding-004" in embed_choice else "embedding-001"
                        try:
                            embeddings = GoogleGenerativeAIEmbeddings(
                                google_api_key=api_key,
                                model=target_model
                            )
                        except Exception as embed_err:
                            st.warning("⚠️ Remote Google Embeddings API failed. Falling back to local FastEmbed...")
                            embeddings = FastEmbedEmbeddings()

                    # In-memory Chroma vectorstore
                    st.session_state.vector_store = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings
                    )
                    st.session_state.processed_file = file_identifier
                    st.success(f"Successfully indexed {len(chunks)} chunks from {len(documents)} pages!")
                
                except Exception as e:
                    if provider == "Google Gemini" and "FastEmbed" not in embed_choice:
                        st.warning("⚠️ Remote Gemini embedding call failed during indexing. Switching to local FastEmbed...")
                        try:
                            embeddings = FastEmbedEmbeddings()
                            st.session_state.vector_store = Chroma.from_documents(
                                documents=chunks,
                                embedding=embeddings
                            )
                            st.session_state.processed_file = file_identifier
                            st.success(f"Successfully indexed {len(chunks)} chunks using FastEmbed!")
                        except Exception as fallback_e:
                            st.error(f"Error processing document: {str(fallback_e)}")
                    else:
                        st.error(f"Error processing document: {str(e)}")
    
    elif uploaded_file and not api_key:
        st.warning("⚠️ Please provide a valid API key in the sidebar to process the document.")

    # Status Dashboard
    if st.session_state.vector_store:
        st.markdown(f"""
        <div style="background: rgba(30, 41, 59, 0.6); padding: 1rem; border-radius: 10px; margin-top: 1rem;">
            <h4>📊 Index Summary</h4>
            <p><strong>Document:</strong> {uploaded_file.name if uploaded_file else 'Active'}</p>
            <p><strong>Total Chunks:</strong> {st.session_state.doc_chunks_count}</p>
            <p><strong>Vector DB:</strong> <span class="badge-success">ChromaDB (In-Memory)</span></p>
            <p><strong>Active Model:</strong> <span class="badge-info">{provider} ({model_name})</span></p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("💡 Upload a PDF above and enter an API Key to activate the Q&A system.")

with col2:
    st.subheader("💬 Retrieval Q&A")
    
    # Display Chat History
    chat_container = st.container(height=450)
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if "sources" in message and message["sources"]:
                    with st.expander("🔍 View Retrieved Context & Sources"):
                        for idx, doc in enumerate(message["sources"]):
                            page_num = doc.metadata.get("page", 0) + 1
                            st.markdown(f"**Source {idx+1} (Page {page_num}):**")
                            st.caption(doc.page_content)

    # Question Input
    user_query = st.chat_input("Ask a question about your document...")

    if user_query:
        if not api_key:
            st.error("Please enter your API Key in the sidebar.")
        elif not st.session_state.vector_store:
            st.error("Please upload and index a PDF document first.")
        else:
            # Append user question to history
            st.session_state.messages.append({"role": "user", "content": user_query})
            with chat_container:
                with st.chat_message("user"):
                    st.write(user_query)

            # Generate Assistant Response using RAG
            with chat_container:
                with st.chat_message("assistant"):
                    with st.spinner("Searching document & generating answer..."):
                        try:
                            # 1. Setup Prompt & Retriever
                            retriever = st.session_state.vector_store.as_retriever(
                                search_type="similarity",
                                search_kwargs={"k": 4}
                            )

                            prompt_template = ChatPromptTemplate.from_template(
                                """You are an expert Document AI Assistant. Answer the question based ONLY on the provided context below.
                                If the information is not in the context, explicitly state that you cannot find it in the document.

                                Context:
                                {context}

                                Question:
                                {input}

                                Answer concisely with accuracy:"""
                            )

                            # 2. Setup LLM & Execute RAG Chain
                            if "Groq" in provider:
                                llm = ChatGroq(
                                    groq_api_key=api_key,
                                    model_name=model_name,
                                    temperature=0.2
                                )
                                document_chain = create_stuff_documents_chain(llm, prompt_template)
                                retrieval_chain = create_retrieval_chain(retriever, document_chain)
                                response = retrieval_chain.invoke({"input": user_query})

                            elif provider == "OpenAI":
                                llm = ChatOpenAI(
                                    openai_api_key=api_key,
                                    model=model_name,
                                    temperature=0.2
                                )
                                document_chain = create_stuff_documents_chain(llm, prompt_template)
                                retrieval_chain = create_retrieval_chain(retriever, document_chain)
                                response = retrieval_chain.invoke({"input": user_query})

                            elif not auto_fallback:
                                llm = ChatGoogleGenerativeAI(
                                    google_api_key=api_key,
                                    model=model_name,
                                    temperature=0.2
                                )
                                document_chain = create_stuff_documents_chain(llm, prompt_template)
                                retrieval_chain = create_retrieval_chain(retriever, document_chain)
                                response = retrieval_chain.invoke({"input": user_query})

                            else:
                                fallback_models = [model_name, "gemini-1.5-flash", "gemini-1.5-flash-8b", "gemini-2.0-flash-lite", "gemini-1.5-pro", "gemini-2.0-flash"]
                                seen = set()
                                candidate_models = [m for m in fallback_models if not (m in seen or seen.add(m))]
                                
                                response = None
                                last_error = None
                                for candidate in candidate_models:
                                    try:
                                        llm = ChatGoogleGenerativeAI(
                                            google_api_key=api_key,
                                            model=candidate,
                                            temperature=0.2
                                        )
                                        document_chain = create_stuff_documents_chain(llm, prompt_template)
                                        retrieval_chain = create_retrieval_chain(retriever, document_chain)
                                        response = retrieval_chain.invoke({"input": user_query})
                                        break
                                    except Exception as err:
                                        last_error = err
                                        err_str = str(err)
                                        if any(k in err_str for k in ["404", "NOT_FOUND", "429", "RESOURCE_EXHAUSTED", "Quota exceeded"]):
                                            time.sleep(1)
                                            continue
                                        else:
                                            raise err
                                
                                if response is None:
                                    raise last_error

                            answer = response["answer"]
                            source_docs = response.get("context", [])

                            # 4. Display Answer
                            st.write(answer)
                            if source_docs:
                                with st.expander("🔍 View Retrieved Context & Sources"):
                                    for idx, doc in enumerate(source_docs):
                                        page_num = doc.metadata.get("page", 0) + 1
                                        st.markdown(f"**Source {idx+1} (Page {page_num}):**")
                                        st.caption(doc.page_content)

                            # Store assistant message in session state
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": source_docs
                            })

                        except Exception as e:
                            err_msg = str(e)
                            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "Quota exceeded" in err_msg:
                                st.warning("""
                                🚨 **Google AI Free-Tier Quota Limit Reached on your IP/Account**
                                
                                Your Google AI Studio API key has hit Google's free-tier rate limit (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`).
                                
                                **Instant Solutions:**
                                1. ⚡ **Use Groq (Recommended & Free)**: Select **Groq (Free Llama 3)** in the sidebar. Get a free instant key at [console.groq.com/keys](https://console.groq.com/keys) (14,400 requests/day free!).
                                2. 🔑 **Use OpenAI**: Select **OpenAI** in the sidebar.
                                3. ⏳ **Wait ~1 Minute**: Wait for Google's rate-limit window to clear.
                                """)
                            else:
                                st.error(f"Error during retrieval/generation: {err_msg}")
