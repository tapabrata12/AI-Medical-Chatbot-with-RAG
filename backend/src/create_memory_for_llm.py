import os

# Set model download location BEFORE imports
os.environ["HF_HOME"] = "D:/AI-Medical-Chatbot-with-RAG/backend/model"
os.environ["TRANSFORMERS_CACHE"] = "D:/AI-Medical-Chatbot-with-RAG/backend/model"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "D:/AI-Medical-Chatbot-with-RAG/backend/model"

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()

# 1. Load PDF file
DATA_PATH = "data/"

def load_pdf(data):
    loader = DirectoryLoader(data, glob="**/*.pdf", loader_cls=PyPDFLoader)
    document = loader.load()
    return document

doc = load_pdf(DATA_PATH)

# 2. Split text
def create_chunks(extracted_data):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_documents(extracted_data)

text_chunks = create_chunks(doc)

# 3. Embedding model
def get_embedding_model():
    # hf = HuggingFaceEmbeddings(model_name='NovaSearch/stella_en_1.5B_v5')
    hf = HuggingFaceEmbeddings(model_name='BAAI/bge-large-en-v1.5')
    # hf = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return hf

embedding_model = get_embedding_model()

# 4. Save FAISS
DB_FAISS_PATH = "vectorstore/db_faiss"
db = FAISS.from_documents(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)
