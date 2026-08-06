from src.state.state import State


class RAGMFChatbotNode:
    """
    Basic Chatbot with Tool Node implementation
    """

    def __init__(self,model):
        self.llm = model

    
    
    def rag_chatbot_node(self, tools):
        """
        Returns a chatbot node function.
        """
        llm_with_tools = self.llm.bind_tools(tools)

        def chatbot_node(state:State):
            """
            Chabot logic for processing the input state and returning a response.
            Use tool only if needed othrwise answer with LLM
            """
            return {"messages": llm_with_tools.invoke(state["messages"])}
        
        return chatbot_node

    