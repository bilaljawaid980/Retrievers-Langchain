from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]
embedding=OpenAIEmbeddings()
vector_store=FAISS.from_documents(
    documents=documents,
    embedding=embedding 
)
retreiver=vector_store.as_retriever(
    search_type='mmr',
    search_kwargs={'k':3,'lambda_mult':1}//1 behaves as normal result
)
query='What is Langchain'
result=retreiver.invoke(query)