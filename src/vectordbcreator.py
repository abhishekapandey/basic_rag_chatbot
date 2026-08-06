from langchain_community.document_loaders import PyPDFLoader,Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

path = r"..\data\Abhishek_Pandey_Technical_Journey_Blog.pdf"



def loader(path):
    """
    Loads the PDF data into the chatbot node.
        """
    if path.endswith(".pdf"):
        pdf_loader = PyPDFLoader(path)
        documents = pdf_loader.load()

    elif path.endswith(".docx"):
        docx_loader = Docx2txtLoader(path)
        documents = docx_loader.load()
        
    return documents

def chunker(documents):
    """
    Chunks the documents into smaller pieces for processing.
    """
        

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=10,
        length_function=len
        )

    chunks = text_splitter.split_documents(documents)

    return chunks

def vector_db_creator(chunks):
    """
    Creates a vector database from the chunks for retrieval.
    """

    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(documents=chunks,
        embedding=embedding,
        persist_directory=r"D:\Abhishek_Pandey\AgenticAIWorkspace\mfapiragbot\db")

    return vectorstore

def create_vectordb(path):
    """
    Creates a vector database from the data for use in the chatbot.
    """

    documents = loader(path)
    chunks = chunker(documents)
    vectorstore = vector_db_creator(chunks)
    print("VectorDB created successfully.")
    return vectorstore

# Create the VectorDB
create_vectordb(path)
