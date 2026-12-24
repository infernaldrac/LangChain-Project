# LangChain RAG Application

A Retrieval-Augmented Generation (RAG) application built with LangChain and Google Gemini that lets you query the *"Leave No Context Behind"* research paper through a conversational AI interface.

---

## Overview

This project demonstrates core LangChain concepts — prompt templates, LLM chains, document loaders, text splitting, vector embeddings, and retrieval — assembled into a working Streamlit web app. It also includes exploratory notebooks covering QnA chains and LangChain agents.

---

## Project Structure

```
Langchain/
├── rag_app.py                  # Main Streamlit RAG application
├── cgbot.py                    # Alternate entry point (same RAG logic)
├── no_context_paper.pdf        # Source document: "Leave No Context Behind"
├── rag_task.ipynb              # Notebook: step-by-step RAG pipeline walkthrough
├── keys/
│   ├── gemini_key.txt          # Google Gemini API key (not committed)
│   └── open_ai_key.txt         # OpenAI API key (not committed)
├── my_chroma_db_/              # Persisted ChromaDB vector store
└── langchain_sample/
    ├── langchain_rag.ipynb     # Notebook: basic QnA chain with Gemini
    └── task_1_internship.ipynb # Notebook: LangChain CSV agent demo
```

---

## How It Works

The RAG pipeline follows these steps:

1. **Load** — `PyPDFLoader` reads `no_context_paper.pdf` page by page.
2. **Split** — `NLTKTextSplitter` breaks the text into overlapping chunks (1 000 tokens, 80-token overlap).
3. **Embed** — `GoogleGenerativeAIEmbeddings` (`models/embedding-001`) converts each chunk into a vector.
4. **Store** — Vectors are persisted in a local **ChromaDB** database (`./my_chroma_db_`).
5. **Retrieve** — On each query, the top-8 most relevant chunks are fetched from ChromaDB.
6. **Generate** — The retrieved context and the user's question are passed to **Gemini 1.5 Pro**, which produces the final answer.
7. **Display** — Streamlit renders the response in the browser.

```
User Question
      │
      ▼
  ChromaDB Retriever  ──► Top-8 Relevant Chunks
                                    │
                                    ▼
                          ChatPromptTemplate
                          (System + Human message)
                                    │
                                    ▼
                        Gemini 1.5 Pro (LLM)
                                    │
                                    ▼
                           StrOutputParser
                                    │
                                    ▼
                          Streamlit UI Response
```

---

## Tech Stack

| Component | Library / Model |
|---|---|
| Framework | LangChain |
| LLM | Google Gemini 1.5 Pro (`gemini-1.5-pro-latest`) |
| Embeddings | Google Generative AI Embeddings (`embedding-001`) |
| Vector Store | ChromaDB |
| PDF Loader | LangChain `PyPDFLoader` |
| Text Splitter | LangChain `NLTKTextSplitter` |
| UI | Streamlit |
| Language | Python 3.12 |

---

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd Langchain
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install streamlit langchain langchain-community langchain-core
pip install langchain-google-genai langchain-text-splitters
pip install chromadb pypdf nltk
```

### 4. Add your API key

Create the `keys/` directory and place your Google Gemini API key in `keys/gemini_key.txt`:

```
keys/
└── gemini_key.txt   ← paste your key here, no quotes
```

> **Note:** Never commit API keys to version control. Add `keys/` to `.gitignore`.

### 5. Run the app

```bash
streamlit run rag_app.py
```

The app opens at `http://localhost:8501`.

---

## Usage

1. Open the app in your browser.
2. Type a question about the *"Leave No Context Behind"* paper in the text area.
3. Click **Generate**.
4. The AI assistant retrieves the most relevant sections of the paper and returns a contextual answer.

---

## Notebooks

| Notebook | Description |
|---|---|
| `rag_task.ipynb` | Full RAG pipeline built step by step: PDF loading → chunking → embeddings → ChromaDB → retrieval → Gemini chain |
| `langchain_sample/langchain_rag.ipynb` | Basic QnA chain: prompt template → Gemini 1.5 Pro → string output parser |
| `langchain_sample/task_1_internship.ipynb` | LangChain CSV agent using `ZERO_SHOT_REACT_DESCRIPTION` to answer analytical questions over a 1 000-row dataset |

---

## Results

The RAG app successfully answers questions grounded in the paper's content. Example:

**Question:** *What is the main contribution of the "Leave No Context Behind" paper?*

**Response (Gemini 1.5 Pro via RAG):**
> The paper introduces **Infini-attention**, a mechanism that integrates compressive memory into the standard attention mechanism of a Transformer. This allows the model to handle infinitely long inputs within a bounded memory and computation budget by combining masked local attention with long-term linear attention in a single block — enabling efficient processing of very long contexts without discarding earlier tokens.

The CSV agent notebook demonstrates tool-use reasoning:

**Question:** *How many rows and columns are there in the data?*

**Agent response:**
> There are **1000 rows** and **8 columns** in the data.

---

## Acknowledgements

- [LangChain](https://www.langchain.com/) — LLM application framework  
- [Google Gemini](https://deepmind.google/technologies/gemini/) — LLM and embeddings  
- [ChromaDB](https://www.trychroma.com/) — open-source vector database  
- Research paper: *"Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention"* (Google DeepMind, 2024)
