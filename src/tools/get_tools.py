#from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import ToolNode
from src.tools.retrievertool import RetrieverTool

def get_tools(chunks):
    """
    Return the list of tools to be used in the chatbot
    """
    retriever_tool = RetrieverTool()
    tools = [retriever_tool.create_retriever_tool(chunks)]
    return tools

def create_tool_node(tools):
    """
    Creates and returns a tool node for the graph
    """
    return ToolNode(tools=tools)