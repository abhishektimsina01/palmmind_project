# this file contains the required ingestin for our rag
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document
from helper import additional_recursive_chunker, vector_store, embedding_model
from langchain_text_splitters import MarkdownHeaderTextSplitter
import pymupdf4llm 
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Any
from database.mongoDB import DocumentMetaData
import os
import uuid

load_dotenv()

class MetaData(BaseModel):
    user_id : str
    chunk_id : str
    meta_data : dict[str, Any]

# common ingestion
async def ingestion(chunks : list[Document]):

    index_name = os.getenv("pinecone_index")
    # check for the index, if not present then create one
    if not vector_store.has_index(index_name):
        vector_store.create_index(
            name=index_name,
            dimension = 3072,
            metric= "cosine",
            spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
            )
        )
    index = vector_store.Index(name = index_name)

    vectors = []
    documents = []
    for chunk in chunks:
        content = chunk.page_content
        embedding = embedding_model.embed_query(content)
        chunk_id = str(uuid.uuid4())
        # embedding
        vectors.append({
            'id' : chunk_id,
            'values' : embedding,
            'metadata' : {
                'content' : content,
            }
        })
        # metadata
        documents.append(DocumentMetaData(
            user_id="user_1",
            chunk_id = chunk_id,
            meta_data = {
                **chunk.metadata
            }
        ))
    # embedding and content stored in vector store
    index.upsert(
        vectors = vectors,
        namespace = "user_1"
    )
    # meta_data of the document stored in mongoDb
    await DocumentMetaData.insert_many(documents)
    print("ingestion finished")

# vector ingestion in vector store
async def ingest_pdf(file_path : str):
    markdown = pymupdf4llm.to_markdown(file_path)
    headers_to_split_on = [
        ('#', "heading 1"),
        ('##', "heading 2"),
        ('###', "heading 3"),
        ('####', "heading 4")
    ]
    markdown_chunks = MarkdownHeaderTextSplitter(headers_to_split_on= headers_to_split_on)
    good_chunks = additional_recursive_chunker(markdown_chunks)
    await ingestion(good_chunks)


async def ingest_docs(file_path : str):
    # ingest the document type here
    pass