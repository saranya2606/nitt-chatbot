# main.py (FULLY FREE VERSION)

import os
from fastapi import FastAPI
from pydantic import BaseModel
from pymongo import MongoClient
from dotenv import load_dotenv

# FREE embeddings
from langchain.embeddings.huggingface import HuggingFaceEmbeddings

# MongoDB vector search
from langchain.vectorstores import MongoDBAtlasVectorSearch

# FREE LLM via Groq
from langchain_community.chat_models import ChatGroq

# LangChain retrieval chain
from langchain.chains import RetrievalQA


load_dotenv()
MONGO_URI = os.getenv('MONGODB_URI')
DB_NAME = os.getenv('MONGO_DB', 'college_bot')
COLLECTION = os.getenv('MONGO_COLLECTION', 'rag_chunks')
EMBED_MODEL = os.getenv('EMBED_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
GROQ_API_KEY = os.getenv('GROQ_API_KEY')


app = FastAPI()

client = MongoClient(MONGO_URI)

# FREE Embeddings
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# MongoDB Vector Store
vectorstore = MongoDBAtlasVectorSearch(
    client=client,
    database=DB_NAME,
    collection_name=COLLECTION,
    embedding=embeddings,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


# FREE LLM using Groq (LLaMA-3 8B or Mixtral)
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="llama3-8b-8192",   # FREE + VERY FAST
    temperature=0
)

# RAG chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)


class Query(BaseModel):
    question: str


@app.post("/ask")
async def ask(q: Query):
    response = qa({"query": q.question})
    return {
        "answer": response["result"],
        "sources": [
            {"source": doc.metadata, "content": doc.page_content[:300]}
            for doc in response["source_documents"]
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
