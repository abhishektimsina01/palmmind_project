# this file contains the required ingestin for our rag
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document
from helper import additional_recursive_chunker, vector_store, embedding_model
from langchain_text_splitters import MarkdownHeaderTextSplitter
import pymupdf4llm 
from dotenv import load_dotenv
import os
import uuid

load_dotenv()

# common ingestion
def ingestion(chunks : list[Document]):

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
    else:
        print("yes")
    index = vector_store.Index(name = index_name)

    vectors = []
    for chunk in chunks:
        content = chunk.page_content
        embedding = embedding_model.embed_query(content)
        chunk_id = str(uuid.uuid4())
        vectors.append({
            'id' : chunk_id,
            'values' : embedding,
            'metadata' : {
                'content' : content,
                'user_id' : "user_1"
            }
        })
    index.upsert(
        vectors = vectors,
        namespace = "user_1"
    )

# vector ingestion in vector store
def ingest_pdf(file_path : str):
    markdown = pymupdf4llm.to_markdown(file_path)
    headers_to_split_on = [
        ('#', "heading 1"),
        ('##', "heading 2"),
        ('###', "heading 3"),
        ('####', "heading 4")
    ]
    markdown_chunks = MarkdownHeaderTextSplitter(headers_to_split_on= headers_to_split_on)
    good_chunks = additional_recursive_chunker(markdown_chunks)
    ingestion(good_chunks)


def ingest_docs(file_path : str):
    # ingest the document type here
    pass


print(ingestion([]))