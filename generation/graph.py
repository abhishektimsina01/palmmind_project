from langgraph.graph import StateGraph, START, END
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, get_buffer_string
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from ingestion.helper import vector_store, embedding_model
from database.mongoDB import DocumentMetaData, InterviewBookingData
from langchain_groq import ChatGroq
from langgraph.types import Send
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import TypedDict, Literal, Annotated, Any
from dotenv import load_dotenv
from datetime import date as d, time as t
from beanie.operators import In
import os
import operator

load_dotenv()

# graph(orchestration) kina ki we have to make decisions and routing.
llm = ChatGroq(model = "llama-3.3-70b-versatile",
               api_key=os.getenv("api_key"))

# state
class InterviewParser(BaseModel):
    name : str | None = None
    email : str | None = None
    date : d | None = None
    time : t | None = None
interview_bookking_parser = PydanticOutputParser(pydantic_object=InterviewParser)

class RoutingParser(BaseModel):
    intent: Literal[
        "rag",
        "booking",
        "follow_up",
        "general"
    ] = Field(description="The primary intent of the user")
    need_rag: bool = Field(description="Whether a new RAG retrieval is required")
    need_booking: bool = Field(description="Whether the booking workflow should be activated")
    rewritten_query: str | None = Field(
        default=None,
        description="Standalone query rewritten using conversation context"
    )
routing_parser = PydanticOutputParser(pydantic_object=RoutingParser)

class BookingDetails(TypedDict):
    name : str | None
    email : str | None
    date : d | None
    time : t | None

class ChatState(TypedDict):
    user_message : str
    messages : Annotated[list[BaseMessage], operator.add]

    intent : Literal["rag", "booking", "follow_up", "general"]
    need_rag : bool
    rewritten_query : str | None

    booking_details : BookingDetails
    booking_status : bool

    response : str


# nodes
async def analyzer(state: ChatState):

    user_message = state["user_message"]
    chat_history = get_buffer_string(
        state.get("messages", [])
    )
    prompt = PromptTemplate(
        template="""
        You are an expert conversation intent classifier.

        Analyze the latest user message using conversation history.

        Classify the intent into:

        1. rag:
        - A new question requiring knowledge base retrieval.
        - need_rag = True
        - need_booking = False
        - rewritten_query = None
        - Use the original user message for retrieval.

        2. booking:
        - User wants to book an interview or provides booking
            details (name, email, date, time).
        - Also applies when providing missing details
            during an ongoing booking.
        - need_rag = False
        - need_booking = True
        - rewritten_query = None

        3. follow_up:
        - User refers to previous conversation.
        - If conversation history is sufficient to answer:
            need_rag = False
            need_booking = False
            rewritten_query = None
        - If additional knowledge base information is required:
            need_rag = True
            need_booking = False
            rewritten_query = A standalone query using
            previous context and the latest user message.

        4. general:
        - Greetings and general conversational questions.
        - need_rag = False
        - need_booking = False
        - rewritten_query = None

        Rules:
        - Always consider conversation history.
        - Only rewrite queries for follow-ups requiring RAG.
        - Never rewrite new standalone RAG queries.
        - Never assume a booking is complete without confirmation.
        - Do not invent missing booking details.

        Conversation history:
        {history}

        Latest user message:
        {query}

        {format_ins}
        """,
        input_variables=["history", "query"],
        partial_variables={
            "format_ins": routing_parser.get_format_instructions()
        }
    )
    chain = prompt | llm | routing_parser
    result = await chain.ainvoke({
        "query": user_message,
        "history": chat_history
    })

    return {
        "intent": result.intent,
        "need_rag": result.need_rag,
        "rewritten_query": result.rewritten_query
    }


async def router1(state : ChatState):
    intent = state["intent"]
    if intent == "booking":
        return "booking"
    
    if intent == "rag":
        return "rag"

    if intent == "follow_up":
        if state["need_rag"]:
            return "rag"
        return "general"
    return "general"

async def general(state: ChatState):
    chat = get_buffer_string(
        state.get("messages", [])
    )
    user_question = state["user_message"]
    prompt = PromptTemplate(
        template="""
        You are a helpful and friendly conversational assistant.

        Answer the user's question naturally and accurately.

        Instructions:
        - Use conversation history to understand follow-up questions.
        - Maintain context from previous messages.
        - Do not invent company-specific information.
        - If information is unavailable, politely say so.

        Conversation history:
        {history}

        Latest user question:
        {query}

        Answer:
        """,
        input_variables=["history", "query"]
    )
    chain = prompt | llm | StrOutputParser()
    response = await chain.ainvoke({
        "history": chat,
        "query": user_question
    })
    return {
        "response": response,
        "messages": [AIMessage(content=response)]
    }


async def multi_turn(state: ChatState):
    if state["intent"] == "rag":
        query = state["user_message"]
    else:
        query = state["rewritten_query"]

    if not query:
        response = "I couldn't understand the question. Could you clarify?"
        return {
            "response": response,
            "messages": [AIMessage(content=response)]
        }
    embedding = embedding_model.embed_query(query)
    index = vector_store.Index(os.getenv("PINECONE_INDEX"))
    matches = index.query(
        top_k=5,
        include_metadata=True,
        namespace="user_1",
        vector=embedding
    )
    chunk_ids = []
    chunks = {}
    for match in matches.matches:
        chunk_ids.append(match.id)
        metadata = match.metadata or {}
        chunks[match.id] = {
            "id": match.id,
            "content": metadata.get("content", ""),
            "score": match.score
        }
    documents = []
    if chunk_ids:
        documents = await DocumentMetaData.find(
            In(DocumentMetaData.chunk_id, chunk_ids),
            DocumentMetaData.user_id == "user_1"
        ).to_list()

    metadata_map = {
        doc.chunk_id: doc.meta_data
        for doc in documents
    }
    retrieved_chunks = []

    for chunk_id in chunk_ids:

        chunk = chunks[chunk_id]

        retrieved_chunks.append({
            "id": chunk_id,
            "content": chunk["content"],
            "score": chunk["score"],
            "meta_data": metadata_map.get(chunk_id, {})
        })

    context = "\n\n".join(
        chunk["content"]
        for chunk in retrieved_chunks
        if chunk["content"]
    )

    if not context:
        response = "I couldn't find relevant information in the knowledge base."

        return {
            "response": response,
            "messages": [AIMessage(content=response)]
        }
    history = get_buffer_string(
        state.get("messages", [])[:-1]
    )
    prompt = PromptTemplate(
        template="""
        You are a helpful RAG assistant.

        Answer the user's question using the retrieved context.

        Instructions:
        - Use conversation history to understand the context.
        - Use retrieved documents as the source of factual answers.
        - Do not invent information that is not present in the context.
        - If the answer is unavailable, clearly say so.
        - Answer the latest user question directly.

        Conversation history:
        {history}

        Retrieved context:
        {context}

        Latest user question:
        {question}

        Answer:
        """,
        input_variables=[
            "history",
            "context",
            "question"
        ]
    )
    chain = prompt | llm | StrOutputParser()
    response = await chain.ainvoke({
        "history": history,
        "context": context,
        "question": state["user_message"]
    })
    return {    
        "response": response,
        "messages": [AIMessage(content=response)]
    }

async def interview_booking(state: ChatState):
    booking_details = state["booking_details"]

    chat_history = get_buffer_string(
        state.get("messages", [])[:-1]
    )

    user_message = state["user_message"]

    # Extract booking details from conversation
    prompt = PromptTemplate(
        template="""
        You are an interview booking assistant.

        Extract the following information from the conversation:
        - name
        - email
        - date
        - time

        Rules:
        - Extract only explicitly provided information.
        - Do not invent missing details.
        - Use YYYY-MM-DD for date.
        - Use HH:MM for time.
        - Return None for unavailable fields.

        Conversation history:
        {history}

        Latest user message:
        {query}

        {format_ins}
        """,
        input_variables=["history", "query"],
        partial_variables={
            "format_ins": interview_bookking_parser.get_format_instructions()
        }
    )

    chain = prompt | llm | interview_bookking_parser

    extracted = await chain.ainvoke({
        "history": chat_history,
        "query": user_message
    })

    # Merge existing booking details with newly extracted details
    updated_details = {
        "name": booking_details.get("name") or extracted.name,
        "email": booking_details.get("email") or extracted.email,
        "date": booking_details.get("date") or extracted.date,
        "time": booking_details.get("time") or extracted.time
    }

    # Find missing details
    missing_fields = [
        field
        for field, value in updated_details.items()
        if value is None
    ]

    # If some details are missing, ask the user
    if missing_fields:
        response = (
            "I need a few more details to complete your interview booking: "
            + ", ".join(missing_fields)
            + "."
        )

        return {
            "booking_details": updated_details,
            "booking_status": False,
            "response": response,
            "messages": [AIMessage(content=response)]
        }

    # All details are available, create the booking
    booking_document = InterviewBookingData(
        name=updated_details["name"],
        email=updated_details["email"],
        date=updated_details["date"],
        time=updated_details["time"]
    )

    await InterviewBookingData.insert_one(
        document=booking_document
    )

    return {
        "booking_details": updated_details,
        "booking_status": True,
        "response": (
            f"Your interview has been successfully booked!\n"
            f"Name: {updated_details['name']}\n"
            f"Email: {updated_details['email']}\n"
            f"Date: {updated_details['date']}\n"
            f"Time: {updated_details['time']}"
        ),
        "messages": [AIMessage(content=response)]
    }

def build_graph():
    workflow = StateGraph(ChatState)
    workflow.add_node("analyzer", analyzer)
    workflow.add_node("rag", multi_turn)
    workflow.add_node("interview_booking", interview_booking)
    workflow.add_node('general', general)

    workflow.add_edge(START, "analyzer")
    workflow.add_conditional_edges("analyzer", router1, {
        'rag' : 'rag',
        'booking' : 'interview_booking',
        'general' : 'general'
    })
    workflow.add_edge('rag', END)
    workflow.add_edge('interview_booking', END)
    workflow.add_edge('general', END)

    graph = workflow.compile()
    return graph

graph = build_graph()