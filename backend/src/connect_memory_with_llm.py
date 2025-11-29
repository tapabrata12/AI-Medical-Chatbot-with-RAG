import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_classic import hub
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
load_dotenv()
GROQ_API_KEY = os.environ.get('GROQ_API_KEY')

# 1. Setup LLM Using Groq API
def load_model():
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.5,
        max_tokens=512,
	    api_key=GROQ_API_KEY
    )
    return llm

model = load_model()

# 2. Load FAISS Vector Store
DB_FAISS_PATH = "vectorstore/db_faiss"

embedding_llm = HuggingFaceEmbeddings(model_name='BAAI/bge-large-en-v1.5')

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_llm,
    allow_dangerous_deserialization=True
)

# Build RAG Chain prompt
retrival_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")

# Document Combiner + Chain
combine_doc_chain = create_stuff_documents_chain(model,retrival_qa_chat_prompt)


rag_chain = create_retrieval_chain(db.as_retriever(search_kwargs={"k":3}),combine_doc_chain)

user_query = input("Enter question: ")

response = rag_chain.invoke({'input':user_query})

print("Result:",response["answer"])