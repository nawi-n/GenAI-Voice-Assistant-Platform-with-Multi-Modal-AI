import os
import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import numpy as np
import glob

logging.basicConfig(level=logging.INFO)

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    logging.error("GOOGLE_API_KEY not found in environment variables.")
    exit("API Key not configured. Please create a .env file and add your key.")
genai.configure(api_key=api_key)

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]
model = genai.GenerativeModel("gemini-2.0-flash", safety_settings=safety_settings)

EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
RAG_FOLDER = os.path.join(os.path.dirname(__file__), "rag_data")
RAG_CHUNK_SIZE = 300
RAG_TOP_K = 3

def load_rag_chunks():
    chunks = []
    sources = []
    for filepath in glob.glob(os.path.join(RAG_FOLDER, "*.txt")):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
            for i in range(0, len(text), RAG_CHUNK_SIZE):
                chunk = text[i:i+RAG_CHUNK_SIZE]
                if chunk.strip():
                    chunks.append(chunk)
                    sources.append(os.path.basename(filepath))
    return chunks, sources

RAG_CHUNKS, RAG_SOURCES = load_rag_chunks()
RAG_EMBEDDINGS = EMBED_MODEL.encode(RAG_CHUNKS) if RAG_CHUNKS else np.array([])

def retrieve_relevant_chunks(query, top_k=RAG_TOP_K):
    if not RAG_CHUNKS:
        return []
    query_emb = EMBED_MODEL.encode([query])[0]
    sims = np.dot(RAG_EMBEDDINGS, query_emb) / (np.linalg.norm(RAG_EMBEDDINGS, axis=1) * np.linalg.norm(query_emb) + 1e-8)
    top_idx = np.argsort(sims)[-top_k:][::-1]
    return [(RAG_CHUNKS[i], RAG_SOURCES[i]) for i in top_idx]

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def read_index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))

app.mount("/static", StaticFiles(directory="static"), name="static")

class PromptRequest(BaseModel):
    prompt: str
    history: list

@app.post("/api/generate")
async def generate_response(request: PromptRequest):
    prompt = request.prompt.strip()
    if not prompt:
        return {"error": "Prompt cannot be empty."}
    logging.info(f"Received prompt: {prompt}")
    try:
        import time
        t0 = time.perf_counter()
        rag_contexts = retrieve_relevant_chunks(prompt)
        context_text = "\n\n".join([f"[Source: {src}]\n{chunk}" for chunk, src in rag_contexts])
        system_instruction = (
            "You are a funny and concise AI assistant also answer in medium length if strictly needed and where the user asks to explain. "
            "Always answer in a very concise, funny, and witty manner. "
            "Strictly do not use emojis" \
            "If possible, use humor, puns, or clever wordplay, but keep it short." \
            "And do not add any symbols but you can add emojis if appropriate." \
            "Do not repeat the question in your answer." \
            "do not use any markdown formatting." \
            "Do not use words like system, user, or assistant in your response."
            "Do not use any markdown formatting." 
        )
        full_prompt = f"{system_instruction}\nContext:\n{context_text}\n\nUser: {prompt}"
        chat = model.start_chat(history=request.history)
        response = chat.send_message(full_prompt)
        response_text = response.text
        if response_text.strip().lower().startswith('system:'):
            response_text = response_text.split(':', 1)[-1].strip()
        if response_text.startswith(system_instruction):
            response_text = response_text[len(system_instruction):].lstrip('\n').lstrip()
        t1 = time.perf_counter()
        latency_ms = int((t1 - t0) * 1000)
        logging.info(f"Response latency: {latency_ms} ms")
        logging.info(f"Generated response: {response_text}")
        return {
            "response": response_text,
            "rag_contexts": [
                {"source": src, "text": chunk} for chunk, src in rag_contexts
            ]
        }
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")
        return {"error": "An error occurred on the server."}

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_text(f"Echo: {data}")
    except WebSocketDisconnect:
        logging.info(f"WebSocket disconnected: {client_id}")