import torch
from clair.model import ClairGPT
from clair.tokenizer import CharTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("clair_checkpoint.pt", map_location=DEVICE, weights_only=False)
tokenizer = CharTokenizer("".join(ckpt["chars"]))
cfg = ckpt["config"]
model = ClairGPT(tokenizer.vocab_size, **cfg).to(DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

prompt = input("Toi: ")
ids = tokenizer.encode(prompt)
if not ids:
    ids = [0]
x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
out = model.generate(x, max_new_tokens=300)
print(tokenizer.decode(out[0].tolist()))
