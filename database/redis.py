from redis.asyncio import Redis
from langchain_core.messages import BaseMessage, message_to_dict
import json

redis_client = Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)


async def save_memory(conversation_id: str, memory: dict):
    key = conversation_id

    await redis_client.set(
        key,
        json.dumps(memory, default=str)
    )


async def get_memory(conversation_id: str):
    key = conversation_id

    data = await redis_client.get(key)

    if data is None:
        return None

    return json.loads(data)


async def update_booking(
    conversation_id: str,
    booking_details: dict,
    status: bool
):
    memory = await get_memory(conversation_id)

    if memory is None:
        return

    if status is False:
        memory["booking"] = {
            "name": booking_details.get("name"),
            "email": booking_details.get("email"),
            "date": booking_details.get("date"),
            "time": booking_details.get("time")
        }

    else:
        # Clear booking details after successful booking
        memory["booking"] = {
            "name": None,
            "email": None,
            "date": None,
            "time": None
        }

    memory["booking_status"] = False

    await save_memory(conversation_id, memory)


async def update_message(
    conversation_id: str,
    messages: list[BaseMessage]
):
    memory = await get_memory(conversation_id)

    if memory is None:
        return

    # Convert LangChain messages into JSON-serializable dictionaries
    memory["messages"] = [
        message_to_dict(msg) for msg in messages
    ]

    await save_memory(conversation_id, memory)