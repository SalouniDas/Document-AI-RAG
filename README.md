# 📄 Document AI — RAG Assistant

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ask-my-document.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)

A lightweight, interactive **Document AI** web application built with **Streamlit**, **LangChain**, and **ChromaDB**. Upload any PDF document, index its contents in-memory using Retrieval-Augmented Generation (RAG), and chat with it in real time with verifiable source citations.

🔗 **Live Demo:** [ask-my-document.streamlit.app](https://ask-my-document.streamlit.app/)

---

## ✨ Features

* **Multi-Provider LLM Support:** Bring your own API key and switch between **Groq** (`openai/gpt-oss-120b`), **Google Gemini**, or **OpenAI** directly from the sidebar.
* **Fast, Local Embeddings:** Uses **FastEmbed** (`fastembed`) for lightweight, CPU-friendly vector embeddings with no GPU required.
* **Configurable Chunking:** Adjust **Chunk Size** and **Chunk Overlap** sliders in the sidebar to tune retrieval granularity.
* **In-Memory Vector Store:** Dynamically indexes uploaded PDFs into an in-memory **ChromaDB** database on the fly.
* **Interactive Chat UI:** Conversational Q&A interface with session message history (`st.chat_message` / `st.chat_input`).
* **Source Document Attribution:** Expandable citation panels displaying the exact retrieved text snippets and page numbers behind every answer.
* **Privacy-First:** API keys are entered securely at runtime (never stored or logged), and uploaded documents are processed transiently in memory.

---

## 🏗️ Architecture

```text
PDF Upload ──► PyPDFLoader ──► RecursiveCharacterTextSplitter
                                         │
                                         ▼
                               FastEmbed Embeddings
                                         │
                                         ▼
                          ChromaDB (In-Memory Vector Store)
                                         │
User Question ──► Similarity Search ─────┴──► Top-k Context Chunks
                                                     │
                                                     ▼
                                     LLM (Groq / Gemini / OpenAI)
                                                     │
                                                     ▼
                                    Answer + Page/Chunk Citations
```

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Frontend / Hosting** | [Streamlit](https://streamlit.io/) & Streamlit Community Cloud |
| **RAG Orchestration** | [LangChain](https://www.langchain.com/) (`langchain`, `langchain-community`, `langchain-classic`) |
| **PDF Parsing** | `pypdf` (`PyPDFLoader`) |
| **Embeddings** | `fastembed` (ONNX Runtime, CPU-optimized) |
| **Vector Database** | `chromadb` (in-memory) |
| **LLM Providers** | Groq (`langchain-groq`), Google Gemini (`langchain-google-genai`), OpenAI (`langchain-openai`) |

---

## 🚀 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/salounidas/document-ai-rag.git
cd document-ai-rag
```

### 2. Create a virtual environment (Python 3.11 recommended)
Using `uv`:
```bash
uv venv .venv --python 3.11
```
Or using standard `venv`:
```bash
python -m venv .venv
```

Activate the environment:
* **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
* **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the app
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser, select your LLM provider, enter your API key, and upload a PDF!

---

## 📦 Key Compatibility Notes

If deploying to **Streamlit Community Cloud** or another hosted environment, keep these settings in mind:

* **Python Version:** Use **Python 3.11** (under *Settings → Advanced settings* on Streamlit Cloud) to ensure smooth wheel compatibility with `onnxruntime` and `fastembed`.
* **Pinned Embedding Dependencies:** In `requirements.txt`, keep compatible upper bounds so bleeding-edge releases don't break LangChain imports:
  ```text
  fastembed>=0.4.0,<0.10.0
  onnxruntime<1.25.0
  huggingface-hub<1.0.0
  ```
* **Groq Model ID:** Uses `openai/gpt-oss-120b` (replaces the retired `llama-3.3-70b-versatile` model on Groq's free/developer tier).

---

## 🗺️ Roadmap

- [ ] Persistent user authentication (Supabase Auth / `streamlit-authenticator`)
- [ ] Multi-session chat history & saved document workspaces
- [ ] OCR support for scanned/image-heavy PDFs
- [ ] Support for additional file types (`.docx`, `.txt`, `.csv`)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).