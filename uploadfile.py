from langchain_community.document_loaders import PyPDFLoader
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings  


#embeddings
embeddings = OllamaEmbeddings(model="llama3.2")

#load the document
loader = PyPDFLoader("ClinicalDermatology.pdf")
pages = loader.load_and_split() 



#url and api key
url = "https://a4433f8f-e80e-4067-b02e-c127e263cc55.us-east4-0.gcp.cloud.qdrant.io:6333"  
api_key = "N8IrtraPhAviG2id7OjVjwyd1UzQccNiT3o_xYW_QqOAQW5ry8hbGQ"


#vector store
qdrant = QdrantVectorStore.from_documents(
    pages,
    embeddings,
    url=url,
    prefer_grpc=True,
    api_key=api_key,
    collection_name="skin",
)
print(pages)