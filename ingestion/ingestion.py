# this file contains the required ingestin for our rag
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document
from ingestion.helper import additional_recursive_chunker, vector_store, embedding_model
from langchain_text_splitters import MarkdownHeaderTextSplitter
import pymupdf4llm 
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Any
from database.mongoDB import DocumentMetaData
from markitdown import MarkItDown
import os
import uuid
import time

load_dotenv()


# common ingestion
async def ingestion(markdown):
    headers_to_split_on = [
        ('#', "heading 1"),
        ('##', "heading 2"),
        ('###', "heading 3"),
        ('####', "heading 4")
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on= headers_to_split_on)
    markdown_chunks = markdown_splitter.split_text(markdown)
    chunks = additional_recursive_chunker(markdown_chunks)
    print("chunking finished")
    print("ingestion started")
    index = vector_store.Index(name = os.getenv("pinecone_index"))

    vectors = []
    documents = []
    
    contents = []
    chunk_ids = []
    for chunk in chunks:
        contents.append(chunk.page_content)
        chunk_ids.append(str(uuid.uuid4()))
    print(len(chunks))
    print("embedding started")
    start = time.perf_counter()
    embedding = embedding_model.embed_documents(contents)
    end = time.perf_counter()
    print(f"Execution time: {end - start:.6f} seconds")
    print("embedding completed")

    for chunk_number in range(len(chunks)):
        content = contents[chunk_number]
        chunk_id = chunk_ids[chunk_number]
        # embedding
        vectors.append({
            'id' : chunk_id,
            'values' : embedding[chunk_number],
            'metadata' : {
                'content' : content,
            }
        })
        # metadata
        documents.append(DocumentMetaData(
            user_id="user_1",
            chunk_id = chunk_id,
            meta_data = {
                **chunks[chunk_number].metadata
            }
        ))
    # embedding and content stored in vector store
    index.upsert(
        vectors = vectors,
        namespace = "user_1"
    )
    print("upserted")
    # meta_data of the document stored in mongoDb
    await DocumentMetaData.insert_many(documents)
    print("ingestion finished")

# vector ingestion in vector store
async def ingest_pdf(file_path : str):
    print("chunking started")
    markdown = pymupdf4llm.to_markdown(file_path)
    await ingestion(markdown)

async def ingest_docs(file_path : str):
    print("chunking started")
    markdowner = MarkItDown()
    result = markdowner.convert(file_path)
    markdown = result.markdown
    await ingestion(markdown)