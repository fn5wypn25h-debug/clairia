import json
from pathlib import Path
import torch
from clair.model import ClairGPT
from clair.tokenizer import CharTokenizer

DATA = Path("data/training.txt")
OUT = Path("clair_checkpoint.pt")
BLOCK_SIZE = 128
STEPS = 3000
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

text = DATA.read_text(encoding="utf-8")
tokenizer = CharTokenizer(text)
ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
if len(ids) < BLOCK_SIZE + 2:
    raise ValueError("Add more text to data/training.txt before training.")

def batch():
    starts = torch.randint(0, len(ids) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([ids[s:s+BLOCK_SIZE] for s in starts]).to(DEVICE)
    y = torch.stack([ids[s+1:s+BLOCK_SIZE+1] for s in starts]).to(DEVICE)
    return x, y

model = ClairGPT(tokenizer.vocab_size, block_size=BLOCK_SIZE).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for step in range(STEPS):
    x, y = batch()
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"step {step}/{STEPS} - loss {loss.item():.4f}")

torch.save({
    "model": model.state_dict(),
    "chars": tokenizer.chars,
    "config": {"block_size": BLOCK_SIZE, "n_embd": 128, "n_head": 4, "n_layer": 4}
}, OUT)
print(f"Saved {OUT}")
