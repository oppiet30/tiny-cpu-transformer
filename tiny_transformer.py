import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.manual_seed(42)
device = torch.device("cpu")

# Replace this text with your own training data.
text = """
The cat sits on the mat.
The dog runs in the garden.
The bird sings in the tree.
The sun shines over the hills.
The little fox sleeps in the woods.
""" * 100

# Character tokenizer
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# Small model configuration
CONTEXT = 64
EMBED = 64
HEADS = 4
LAYERS = 2
BATCH = 8
STEPS = 2000
LR = 0.001
VOCAB = len(chars)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.token = nn.Embedding(VOCAB, EMBED)
        self.position = nn.Embedding(CONTEXT, EMBED)

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=EMBED,
                nhead=HEADS,
                dim_feedforward=64,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
            for _ in range(LAYERS)
        ])

        self.norm = nn.LayerNorm(EMBED)
        self.output = nn.Linear(EMBED, VOCAB)

        # Prevent attention to future characters.
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(CONTEXT, CONTEXT, dtype=torch.bool),
                diagonal=1
            )
        )

    def forward(self, x):
        _, length = x.shape
        positions = torch.arange(length, device=x.device)

        x = self.token(x) + self.position(positions)

        for layer in self.layers:
            x = layer(x, src_mask=self.mask[:length, :length])

        return self.output(self.norm(x))

    @torch.no_grad()
    def generate(self, x, count=200):
        self.eval()
        for _ in range(count):
            logits = self(x[:, -CONTEXT:])
            temperature = 0.6
            probabilities = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            next_token = torch.multinomial(probabilities, 1)
            x = torch.cat([x, next_token], dim=1)
        return x


model = TinyTransformer().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

print("Device:", device)
print("Parameters:", sum(p.numel() for p in model.parameters()))

model.train()

for step in range(1, STEPS + 1):
    starts = torch.randint(len(data) - CONTEXT, (BATCH,))

    x = torch.stack([data[i:i + CONTEXT] for i in starts])
    y = torch.stack([data[i + 1:i + CONTEXT + 1] for i in starts])

    optimizer.zero_grad(set_to_none=True)

    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))

    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step}/{STEPS} | Loss {loss.item():.4f}")

torch.save({
    "model": model.state_dict(),
    "chars": chars,
    "config": {
        "context": CONTEXT,
        "embed": EMBED,
        "heads": HEADS,
        "layers": LAYERS
    }
}, "tiny_transformer.pt")

print("\nModel saved.")

prompt = "The "
seed = torch.tensor([[stoi[c] for c in prompt]])
result = model.generate(seed, 200)[0].tolist()

print("\nGenerated text:")
print("".join(itos[i] for i in result))

