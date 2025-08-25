from langchain_community.retrievers import WikipediaRetriever


retriever=WikipediaRetriever(top_k_results=2,lang='en')
query='Geopolitical history of india and pakistan with respect to china ?'
docs=retriever.invoke(query)
print(docs)
