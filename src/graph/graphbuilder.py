from langgraph.graph import StateGraph, START, END
from src.state.state import State
from src.nodes.rag_chatbot_node import RAGMFChatbotNode
#from src.nodes.chatbot_with_tool_node import ChatbotWithToolNode
from src.tools.get_tools import get_tools, create_tool_node
#from src.langgraphagenticai.nodes.ai_news_node import AINewsNode
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

class GraphBuilder:
    def __init__(self, model):
        self.llm = model
        self.graph_builder = StateGraph(State)

    def basic_chatbot_build_graph(self):
        """
        Builds a basic chatbot graph using LangGraph,
        This method initializes a chatbot node using the "RAGMFChatbotNode" class and integrates it into the graph.
        The chatbot node is set as both the entry and exit point of the graph.
        """
        pdf_doc_path = r"data\Abhishek_Pandey_CV.pdf"
        tools = get_tools(pdf_doc_path)
        tool_node = create_tool_node(tools)
        self.rag_chatbot_node = RAGMFChatbotNode(self.llm)
        self.graph_builder.add_node("chatbot",self.rag_chatbot_node.rag_chatbot_node(tools))
        self.graph_builder.add_node("tools", tool_node)

        self.graph_builder.add_edge(START,"chatbot")
        self.graph_builder.add_conditional_edges("chatbot",tools_condition)
        #print(f"Process: {self.basic_chatbot_node.process}")
        self.graph_builder.add_edge("tools","chatbot")
        self.graph_builder.add_edge("chatbot",END)
        print(f"RAG MF Chatbot Loaded")

    

    def setup_graph(self, usecase: str):
        """
        Sets up the graph for the selected use case.
        """
        
        if usecase== "RAG MF Chatbot":
            self.basic_chatbot_build_graph()
            compiled_graph = self.graph_builder.compile(checkpointer=checkpointer)
            
        return compiled_graph
