from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from contextlib import asynccontextmanager
from datetime import datetime
from ingestion import ingest_docs, ingest_pdf
from database.connection import connect_db, close_db
import os 
import shutil

load_dotenv()

@asynccontextmanager
async def lifespan(app : FastAPI):
    await connect_db()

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
        ingest_pdf(file_path)
    # if the file is a docs then:
    else:
        ingest_docs(file_path)

    # remove the file after making the chunks and saving them
    if os.path.exists(file_path):
        os.remove(file_path)

    return {
        "file" : f"{file.filename} is stored as the {exten}",
        "status" : "file is saved"
    }