import os
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from clair.model import ClairGPT
from clair.tokenizer import CharTokenizer

app = FastAPI(title="CLAIR AI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with your Netlify domain before production.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = None
tokenizer = None

def load_model():
    global model, tokenizer
    path = "clair_checkpoint.pt"
    if not os.path.exists(path):
        return
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    tokenizer = CharTokenizer("".join(ckpt["chars"]))
    model = ClairGPT(tokenizer.vocab_size, **ckpt["config"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

load_model()

@app.get("/")
def root():
    return {"name": "CLAIR", "status": "online", "model_loaded": model is not None}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/chat")
def chat(request: ChatRequest):
    if model is None or tokenizer is None:
        return {
            "reply": "Le moteur CLAIR est en ligne, mais aucun modèle entraîné n'est encore installé."
        }
    ids = tokenizer.encode(request.message)
    if not ids:
        return {"reply": "Je n'ai pas pu lire ce message."}
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        output = model.generate(x, max_new_tokens=160)
    decoded = tokenizer.decode(output[0].tolist())
    reply = decoded[len(request.message):].strip()
    return {"reply": reply or "Je n'ai pas encore appris à répondre correctement."}
