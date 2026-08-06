from langgraph_cli import config
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

import json

class DisplayResultStreamlit:
    def __init__(self, usecase,graph,user_message,config):
        self.usecase = usecase
        self.graph = graph
        self.user_message = user_message
        self.config = config

    def display_result_on_ui(self):
        usecase = self.usecase
        graph = self.graph
        user_message = self.user_message
        config = self.config
        print(f"Config: {config}")
        if usecase =="RAG MF Chatbot":
            if user_message:
                response = graph.invoke({"messages": [("user", user_message)]}, config=config)
                answer = response["messages"][-1].content
                print(f"Response: {answer}")
                st.session_state.history.append({"user": user_message, "assistant": answer})
                print(f"History: {st.session_state.history}")
                for value in st.session_state.history:
                    print(f"Question: {value['user']}, Answer: {value['assistant']}")
                    with st.chat_message("user"):
                        st.write(value['user'])
                    with st.chat_message("assistant"):
                        st.write(value['assistant'])





                