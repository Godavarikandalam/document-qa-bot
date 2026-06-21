from src.query import query_rag_pipeline
import streamlit as st
import sys
import os

# Fix path
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')))


st.set_page_config(page_title="📚 Document Q&A Bot", page_icon="📚")
st.title("📚 Document Q&A Bot")
st.markdown("Ask any question about your uploaded documents!")

user_question = st.text_input("🔍 Enter your question:")

if st.button("Ask"):
    if user_question.strip():
        with st.spinner("Searching documents..."):
            result = query_rag_pipeline(user_question)
        st.markdown("### 🤖 Answer")
        st.write(result["answer"])
        st.markdown("### 📎 Sources")
        for citation in result["citations"]:
            st.write(f"- {citation}")
    else:
        st.warning("Please enter a question first!")
