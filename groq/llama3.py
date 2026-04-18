import streamlit as st
import os
import time
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

load_dotenv()

# Load API Keys
groq_api_key = os.getenv("GROQ_API_KEY")

st.title("ChatGroq + Llama3 RAG Demo")

# LLM
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

# Prompt
prompt = ChatPromptTemplate.from_template(
    """
Answer the question based only on the provided context.

<context>
{context}
</context>

Question: {input}
"""
)

# Vector Embedding Function


def vector_embedding():

    if "vectors" not in st.session_state:

        st.session_state.embeddings = OllamaEmbeddings(
            model="nomic-embed-text")

        st.session_state.loader = PyPDFDirectoryLoader("./groq/us_census")

        st.session_state.docs = st.session_state.loader.load()

        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        st.session_state.final_documents = (
            st.session_state.text_splitter.split_documents(
                st.session_state.docs
            )
        )

        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents,
            st.session_state.embeddings
        )


# UI
prompt1 = st.text_input("Enter Your Question From Documents")

if st.button("Documents Embedding"):
    vector_embedding()
    st.write("Vector Store DB Is Ready")


# Query
if prompt1 and "vectors" in st.session_state:

    document_chain = create_stuff_documents_chain(llm, prompt)

    retriever = st.session_state.vectors.as_retriever()

    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    start = time.process_time()

    response = retrieval_chain.invoke({"input": prompt1})

    st.write(response["answer"])

    st.write("Response time:", time.process_time() - start)

    # Similarity search
    with st.expander("Document Similarity Search"):
        for i, doc in enumerate(response["context"]):
            st.write(doc.page_content)
            st.write("--------------------------------")
