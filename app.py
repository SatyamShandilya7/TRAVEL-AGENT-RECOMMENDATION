"""
app.py
------
FastAPI backend for QuanTrip AI.

On startup it:
  1. loads the data (places + blogs)
  2. builds / loads the two Chroma collections
  3. creates all the helpers (generator, budget, recommender, qa, ...)
  4. fills the LangChain tools box (init_tools)
  5. builds the LangGraph brain (ChatBrain)

Routes:
  GET  /          -> home page      (frontend/templates/index.html)
  GET  /chatbot   -> chatbot UI     (frontend/templates/chat.html)
  POST /chat      -> run the brain, remember state per session_id
  POST /reset     -> clear a session
  /static/*       -> CSS / JS / assets (frontend/static)
"""

import os
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from langchain_huggingface import HuggingFaceEmbeddings

# ---- RAG layer (rag/src) ----
from rag.src.loader import DocumentLoader
from rag.src.vectorizer import Vectorizer
from rag.src.generator import Generator

# ---- Agent layer (agent) ----
from agent.budget import BudgetEstimator
from agent.city_index import CityIndex
from agent.recommender import Recommender
from agent.qa import QA
from agent.tools import init_tools
from agent.graph import ChatBrain


# ---------- CONFIG ----------
DATA_FOLDER = "data"
CHROMA_DIR = "rag/chroma_db"                       # <-- DB lives under rag/
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

FRONTEND_DIR = "frontend"
TEMPLATES_DIR = os.path.join(FRONTEND_DIR, "templates")
STATIC_DIR = os.path.join(FRONTEND_DIR, "static")


app = FastAPI(title="QuanTrip AI")

# simple in-memory memory:  session_id -> conversation state
SESSIONS = {}
BRAIN = None


@app.on_event("startup")
def setup():
    global BRAIN
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

    # 1. embedding + vectorizer
    embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorizer = Vectorizer(CHROMA_DIR, embedding)

    # 2. load data (needed for the city index either way)
    loader = DocumentLoader(DATA_FOLDER)
    place_docs, blog_docs = loader.load_documents()

    # 3. build the DB once, load it afterwards
    if vectorizer.exists():
        places_db, blogs_db = vectorizer.load_vector_store()
    else:
        places_db, blogs_db = vectorizer.build_vector(place_docs, blog_docs)

    # 4. helpers
    generator = Generator(GEMINI_MODEL, GEMINI_API_KEY)
    budget = BudgetEstimator()
    city_index = CityIndex(place_docs, blog_docs)
    recommender = Recommender(city_index, generator)
    qa = QA(vectorizer.blog_retriever(blogs_db, k=3), generator)

    # 5. give the LangChain tools everything they need
    init_tools(recommender, city_index, generator, budget,
               qa, vectorizer, places_db)

    # 6. build the LangGraph brain
    BRAIN = ChatBrain(recommender, city_index, generator)
    print("QuanTrip AI is ready ✅")


# ---------- request shape ----------
class ChatRequest(BaseModel):
    session_id: str
    message: str = ""
    intent: str = ""      # optional: set when a starter button is clicked


# ---------- API ----------
@app.post("/chat")
def chat(req: ChatRequest):
    state = SESSIONS.get(req.session_id, {})
    state["user_message"] = req.message
    # a button click sets the intent (only when NOT mid-flow)
    if req.intent and not state.get("stage"):
        state["intent"] = req.intent

    state = BRAIN.handle(state)          # run the LangGraph brain
    SESSIONS[req.session_id] = state     # remember for the next message
    return {"reply": state.get("bot_response", "Sorry, I didn't get that.")}


@app.post("/reset")
def reset(req: ChatRequest):
    SESSIONS.pop(req.session_id, None)
    return {"reply": "New chat started."}


# ---------- serve the frontend ----------
@app.get("/")
def home():
    return FileResponse(os.path.join(TEMPLATES_DIR, "index.html"))


@app.get("/chatbot")
def chatbot_page():
    return FileResponse(os.path.join(TEMPLATES_DIR, "chat.html"))

@app.get("/favicon.ico")
def favicon():
    path = os.path.join(STATIC_DIR, "favicon.ico")
    return FileResponse(path) if os.path.exists(path) else Response(status_code=204)


# static assets (css/js/images) — mount LAST so it doesn't shadow the routes above
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
