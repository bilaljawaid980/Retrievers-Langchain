from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]
embeddings=OpenAIEmbeddings()
vector_store=Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
     collection_name="my_collection"
)
retriever=vector_store.as_retriever(search_kwargs={'k':2})
query='What is OpenAI used for ?'
result=retriever.invoke(query)
print(result)
