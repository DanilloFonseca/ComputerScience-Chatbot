import os
import fitz
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document
from langchain_groq import ChatGroq

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "..", "ppc.pdf")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant"
)

def load_pdf_as_documents():
    doc = fitz.open(PDF_PATH)
    documents = []
    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        print(f"Página {page_num + 1}: {len(text)} caracteres")
        if text.strip():
            documents.append(Document(page_content=text, metadata={"page": page_num + 1}))
    print(f"Total de documentos com texto: {len(documents)}")
    return documents

def build_vectorstore():
    documents = load_pdf_as_documents()
    if not documents:
        raise ValueError("Nenhum documento com texto foi carregado do PDF!")
    print("Criando índice vetorial...")
    vectorstore = FAISS.from_documents(documents, embedding)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print("Índice salvo com sucesso.")
    return vectorstore

def load_vectorstore():
    return FAISS.load_local(FAISS_INDEX_PATH, embedding, allow_dangerous_deserialization=True)


def ask_question(question: str) -> str:
    vectorstore = load_vectorstore()
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        return_source_documents=True
    )
    result = qa_chain({"query": question})
    sources = result.get("source_documents", [])
    pages = [str(doc.metadata.get("page")) for doc in sources if doc.metadata.get("page") is not None]
    if pages:
        return f"{result['result']} (Referência: página(s) {', '.join(pages)})"
    return result['result']
