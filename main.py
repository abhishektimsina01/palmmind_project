from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from contextlib import asynccontextmanager
from datetime import datetime
from ingestion.ingestion import ingest_docs, ingest_pdf, vector_store
from pinecone import ServerlessSpec
from ingestion.helper import embedding_model
from database.connection import connect_db, close_db
from database.mongoDB import DocumentMetaData
import os 
import shutil

load_dotenv()

@asynccontextmanager
async def lifespan(app : FastAPI):
    await connect_db()

    if not vector_store.has_index(os.getenv("pinecone_index")):
        vector_store.create_index(
            name=os.getenv("pinecone_index"),
            dimension = 3072,
            metric= "cosine",
            spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
            )
        )
        print("index created")

    yield

    await close_db()

app = FastAPI(lifespan=lifespan)

@app.post("/ingest_document")
async def ingest_document(file : UploadFile = File(...)):

    # check whether the file is pdf or text only
    if file.content_type not in ["application/pdf", "text/plain"]:
        raise HTTPException(
            status_code=400,
            detail="Only pdf and text file are accepted"
        )
    
    # select the directory where we have to store the pdf file
    directory = "uploads"
    os.makedirs(directory, exist_ok=True)

    # destination file_path
    timestamp = int(datetime.now().timestamp())
    safe_filename, _, exten = file.filename.rpartition(".")
    file_path = os.path.join(directory, f"{safe_filename}_{timestamp}.{exten}")

    # copy the file content with the strcure information to the destination
    with open(file_path, "wb") as destination_file :
        shutil.copyfileobj(file.file, destination_file)

    # if the file is a pdf file then:
    if file.content_type == "application/pdf":
        await ingest_pdf(file_path)
    # if the file is a docs then:
    else:
        await ingest_docs(file_path)

    # remove the file after making the chunks and saving them
    if os.path.exists(file_path):
        os.remove(file_path)

    return {
        "file" : f"{file.filename} is stored as the {exten}",
        "status" : "file is saved"
    }


@app.get("/delete_all")
async def delete_all():
    # delete everything from the mongodb collection
    await DocumentMetaData.delete_all()
    if vector_store.has_index("rag-index"):
        vector_store.delete_index("rag-index")
        vector_store.create_index(
            name=os.getenv("pinecone_index"),
            dimension = 3072,
            metric= "cosine",
            spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
            )
        )
    return {
        'message' : "deleted the data"
    }