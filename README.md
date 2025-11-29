# 🧠 AI Medical Chatbot with RAG  

A Retrieval-Augmented Generation (RAG) based medical question-answering chatbot built using **LangChain**, **FAISS**, **HuggingFace embeddings**, **Groq LLaMA 3.1**, and **Streamlit**.

This system allows users to ask medical-related questions, and the chatbot retrieves relevant information from a PDF knowledge base (DSM-5 document) and generates accurate, context-aware answers.

---

## 🚀 Features
- **RAG Pipeline** using:
  - FAISS Vectorstore  
  - BAAI/bge-large-en-v1.5 embeddings  
  - LLaMA-3.1-8B-Instant (Groq API)
- **PDF Knowledge Base** ingestion & chunking
- **High-quality text embeddings**
- **Fast LLM inference via Groq**
- **Streamlit UI**
- **Persistent vectorstore**
- Clean folder structure
- Works offline (except LLM calls)
- Secure environment variable usage

---

## 📁 Project Structure
```

AI-Medical-Chatbot-with-RAG/
│
├── backend/
│   ├── model/                         # HuggingFace model cache (ignored in Git)
│   │   ├── .locks/
│   │   ├── models--BAAI--bge-large-en-v1.5/
│   │   └── xet/
│   │
│   └── src/
│       ├── data/
│       │   └── Diagnostic and Statistical Manual of Mental Disorders.pdf
│       │
│       ├── vectorstore/
│       │   └── db_faiss/              # FAISS index + pickle
│       │
│       ├── connect_memory_with_llm.py # Querying script
│       └── create_memory_for_llm.py   # PDF → Embeddings → FAISS
│
├── template.py                        # Streamlit frontend
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md

````

---

## 🧰 Tech Stack

| Component        | Technology                           |
|------------------|--------------------------------------|
| UI               | Streamlit                            |
| LLM              | Groq – LLaMA-3.1-8B-Instant          |
| Embeddings       | HuggingFace – BAAI/bge-large-en-v1.5 |
| Vectorstore      | FAISS                                |
| RAG Framework    | LangChain                            |
| Document Loader  | PyPDFLoader                          |
| Environment Vars | python-dotenv                        |

---

## ⚙️ Installation & Setup

### **1. Clone the repository**
```bash
git clone https://github.com/YOUR-USERNAME/AI-Medical-Chatbot-with-RAG.git
cd AI-Medical-Chatbot-with-RAG
````

---

### **2. Create a virtual environment**

```bash
python -m venv .venv
source .venv/Scripts/activate     # Windows
# OR
source .venv/bin/activate         # macOS/Linux
```

---

### **3. Install dependencies**

```bash
pip install -r requirements.txt
```

---

### **4. Set up environment variables**

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

🔑 Get your API key from: [https://console.groq.com/](https://console.groq.com/)

---

## 🔧 Preparing the Vectorstore (Only Needed Once)

If you downloaded/cloned this repo including vectorstore files, **you can skip this step**.

If you want to regenerate embeddings:

```bash
cd backend/src
python create_memory_for_llm.py
```

This will:

* Load the DSM-5 PDF
* Split into chunks
* Embed using bge-large-en-v1.5
* Save a FAISS vectorstore at `backend/src/vectorstore/db_faiss/`

---

## ▶️ Running the Chatbot (Streamlit UI)

From project root:

```bash
streamlit run template.py
```

This will open a browser window where you can chat with the medical RAG assistant.

---

## 🧠 How It Works (RAG Pipeline Diagram)

1. **Document Loading** → Loads the DSM-5 PDF
2. **Text Splitting** → Chunks text into 1000-char segments
3. **Embedding** → Converts chunks into vectors using HuggingFace
4. **FAISS Indexing** → Saves searchable vector database
5. **User Query** → Sent to RAG pipeline
6. **Retriever** → Finds the most relevant chunks
7. **LLM** → LLaMA-3.1-8B-Instant generates the final answer

---

## 📝 Key Python Files

### **📄 create_memory_for_llm.py**

* Loads PDF
* Splits into chunks
* Embeds using BAAI/bge-large-en-v1.5
* Saves FAISS index

### **📄 connect_memory_with_llm.py**

* Loads FAISS
* Runs RAG inference
* Accepts terminal input

### **📄 template.py**

* Streamlit chat UI
* Connects RAG pipeline to Groq LLM
* Shows user + assistant messages in chat format

---

## 🛡️ `.gitignore` Highlights

Large model directories excluded:

```
backend/model/models--BAAI--bge-large-en-v1.5
backend/model/xet/
backend/model/.locks/
```

Sensitive or unnecessary files excluded:

```
.env
.vscode/
.idea/
__pycache__/
*.bin *.pt *.safetensors
```

Vectorstore & data are **included** since they are small & required.

---

## ❗ Troubleshooting

### ❌ **Error: Failed to load FAISS**

→ Run:

```bash
python backend/src/create_memory_for_llm.py
```

### ❌ **Groq API key missing**

Ensure `.env` contains:

```
GROQ_API_KEY=your_key
```

### ❌ **Streamlit not updating**

Clear cache:

```bash
streamlit cache clear
```

---

## 📄 License

This project is licensed under the MIT License — feel free to use and modify.

---

## ⭐ Acknowledgements

* LangChain Team
* HuggingFace
* Groq LLaMA-3.1 models
* FAISS by Meta
* Streamlit

---
