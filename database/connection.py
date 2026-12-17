from pymongo import AsyncMongoClient
from dotenv import load_dotenv
from beanie import init_beanie
from database.mongoDB import DocumentMetaData
import os

load_dotenv()

client = AsyncMongoClient(os.getenv("mongo_docker_image"))

# connection with db
async def connect_db():
    await init_beanie(
        database=client['my_database'],
        document_models=[DocumentMetaData]
    )

# close connection with db
async def close_db():
    await client.close()