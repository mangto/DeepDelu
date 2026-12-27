"""Run from the repository root with python -m examples.tiny_gpt."""

import numpy as np

from deepdelu import AdamW, CharTokenizer, GPT, nn


def train(steps=100):
    # Four made-up lines, each paired with its one-character shift.
    lines = ["milo sees a star.\n", "nori sees a moon.\n",
             "milo owns a kite.\n", "nori owns a boat.\n"]
    tokenizer = CharTokenizer("".join(lines))
    tokens = np.array([tokenizer.encode(line) for line in lines])
    x, y = tokens[:, :-1], tokens[:, 1:]
    model = GPT(len(tokenizer), context_size=x.shape[1], dim=24,
                num_heads=3, num_layers=1, seed=7)
    optimizer = AdamW(model.parameters(), lr=0.008)
    history = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.cross_entropy(model(x), y)
        history.append(loss.item())
        loss.backward()
        optimizer.step()
    return model, tokenizer, history


if __name__ == "__main__":
    model, tokenizer, losses = train()
    print(f"Training cross-entropy {losses[0]:.4f} -> {losses[-1]:.4f}")
    for prompt in ("milo sees", "nori owns"):
        ids = model.generate(tokenizer.encode(prompt), 9, temperature=0)
        print(tokenizer.decode(ids).rstrip())
