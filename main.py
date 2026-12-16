from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import Annotated, TypedDict, Literal
from fastapi import FastAPI, HTTPException, UploadFile, File
from pinecone import Pinecone
import pymupdf4llm
from pathlib import Path
import os   
import shutil

load_dotenv()

embedding_model = OllamaEmbeddings(model="llama3.2")

app = FastAPI()

vector_store = Pinecone(api_key= os.getenv("pinecone_api_key"))

def additional_recursive_chunker(markdown_chunks : list[Document], chunk_size = 500, chunk_overlap = 100) -> list[Document]:
    good_chunk = []
    chunk_count = 0
    recursive_text_splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size, 
                                                             chunk_overlap = chunk_overlap, 
                                                             separators=["\n\n", "\n", ". ", " ", ""])
    for chunk in markdown_chunks:
        if(len(chunk.page_content) > chunk_size):
            meta_data = chunk.metadata
            chunks = recursive_text_splitter.split_documents([chunk])
            for i in chunks:
                chunk_count = chunk_count + 1
                i.metadata["chunk_id"] = chunk_count
                good_chunk.append(i)
            chunk_count = 0
        else:
            good_chunk.append(chunk)
    return good_chunk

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
    safe_filename = os.path.basename(file.filename)
    file_path = os.path.join(directory, safe_filename)
    exten = os.path.splitext(safe_filename)[1][1:].lower()

    # copy the file content with the strcure information to the destination
    with open(file_path, "wb") as destination_file :
        shutil.copyfileobj(file.file, destination_file)

    # if the text is a pdf file then:
    if file.content_type == "application/pdf":
        markdown = pymupdf4llm.to_markdown(file_path)
        # split the document on the basis of this header which is in the markdown
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
        ]
        # to preserver the structure-aware chunking
        markdown_chunker = MarkdownHeaderTextSplitter(headers_to_split_on = headers_to_split_on)
        markdown_chunks = markdown_chunker.split_text(markdown)

        # use the recursive text splitter to split the chunk into more chunks as
        # the chunk is the whole content in the smallest header, which can be too much to embed without loss of meaning
        final_chunks = additional_recursive_chunker(markdown_chunks)

        # ingestion
        raw_contents = []
        meta_data = []
        for chunk in final_chunks:
            raw_contents.append(chunk.page_content)
            meta_data.append(chunk.metadata)
        # embedding
        embeddings = embedding_model.embed_documents(raw_contents)
        

            
    else:
        # use the recursive or the fixed-size splitter to split the text
        pass

    if os.path.exists(file_path):
        os.remove(file_path)
    return {
        "file" : f"{file.filename} is stored as the {exten}",
        "status" : "file is saved"
    }