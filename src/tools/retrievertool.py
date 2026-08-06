
from langchain_core.tools.retriever import create_retriever_tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

class RetrieverTool:
    def __init__(self):
        pass


    def vector_db_creation(self, chunks):
        """
        Creates a vector database from the chunks for retrieval.
        """

        embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        vectorstore = Chroma(embedding_function=embedding,
            persist_directory=r"D:\Abhishek_Pandey\AgenticAIWorkspace\mfapiragbot\db")

        return vectorstore

    def retriever(self, vectorstore):
        """
        Creates a retriever from the vector database for querying.
        """

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        return retriever

    def retriever_tool_creation(self, retriever):
        """
        Creates a retriever tool from the retriever for use in the chatbot.
        """

        retriever_tool = create_retriever_tool(retriever,name="resume_retriever",
                     description="Use this tool to answer questions related to personal resume.")

        return retriever_tool
    def create_retriever_tool(self, chunks):
        """
        Creates a retriever tool from the PDF data for use in the chatbot.
        """
        vectorstore = self.vector_db_creation(chunks)
        retriever = self.retriever(vectorstore)
        retriever_tool = self.retriever_tool_creation(retriever)

        return retriever_tool
