from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings
from llm import token 
import streamlit as st 
from qdrant_client import QdrantClient

# Use a model that produces 4096-dimensional embeddings
embeddings = OllamaEmbeddings(model="llama3.2")



 
url = "https://a4433f8f-e80e-4067-b02e-c127e263cc55.us-east4-0.gcp.cloud.qdrant.io:6333"  
api_key = "N8IrtraPhAviG2id7OjVjwyd1UzQccNiT3o_xYW_QqOAQW5ry8hbGQ"

# Initialize Qdrant client
client = QdrantClient(url=url, api_key=api_key)

# Create a new collection
qdrant = QdrantVectorStore(
    client=client,
    collection_name="braintumour",
  # Use a new collection name
    embedding=embeddings
)


st.title("VIRTUAL AI HEALTH ASSISTANT")

uploaded_file = st.file_uploader("Choose an image file", type=['jpg', 'jpeg', 'png'])
if uploaded_file is not None:
    # Display the image
    st.image(uploaded_file, caption='Uploaded Image')
    # Convert image bytes to base64 string for API
    import base64
    image_bytes = base64.b64encode(uploaded_file.getvalue()).decode('utf-8')
    image_url = f"data:image/jpeg;base64,{image_bytes}"
    
question = st.text_input("enter your question ")

chunks = qdrant.similarity_search(question, k=5)    

prompt = f"""
context :{chunks}

Question: {question}

Check it the given image is skin disease or not. If not tell "I dont know" and do not answer the question.
Else Answer the question based on the image.
"""

if st.button("Get Answer"):
    try:
        # Format messages for GPT-4 Vision API
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},  # Using the full prompt
                    {"type": "image_url", "image_url": image_url}
                ]
            }
        ]
        
        ret = token(messages, "gpt-4-vision-preview", None)  # Using OpenAI's vision model
        st.write(ret)
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        print(f"Error details: {e}")
