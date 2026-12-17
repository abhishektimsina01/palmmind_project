from beanie import Document
from pydantic import Field
from typing import Any
from datetime import datetime, timezone


class DocumentMetaData(Document):
    # this contains the strcutre of the data to be stored
    user_id : str
    chunk_id : str
    file_name : str
    meta_data : dict[str, Any] = Field(default_factory= dict)

    created_at : datetime = Field(
        default_factory=lambda : datetime.now(timezone.utc)
    )

    class Settings:
        name = "document_metadata"