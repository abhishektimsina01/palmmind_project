from beanie import Document
from pydantic import Field
from typing import Any
from datetime import datetime, timezone, date as d, time


class DocumentMetaData(Document):
    # this contains the strcutre of the data to be stored
    user_id : str
    chunk_id : str
    meta_data : dict[str, Any] = Field(default_factory= dict)

    created_at : datetime = Field(
        default_factory=lambda : datetime.now(timezone.utc)
    )

    class Settings:
        name = "document_metadata"

class InterviewBookingData(Document):
    # this contains the strcture of the interview details
    name : str
    email : str
    date : d
    time : time
    created_at : datetime = Field(
        default_factory=lambda : datetime.now(timezone.utc)
    )

    class Settings:
        name = "interview_booking_data"