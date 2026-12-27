"""A small decoder-only language model for educational CPU experiments."""

import numpy as np

from deepdelu import nn
from deepdelu.engine.tensor import no_grad
from deepdelu.nn.layers import _ids
from deepdelu.nn.attention import _valid_tokens


class CharTokenizer:
    """Deterministic Unicode character vocabulary, with no unknown token."""

    def __init__(self, text):
        if not isinstance(text, str) or not text:
            raise ValueError("Supply a nonempty string.")
        self.chars = "".join(sorted(set(text)))
        self._index = {char: i for i, char in enumerate(self.chars)}

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        try:
            return [self._index[char] for char in text]
        except KeyError as e:
            raise ValueError(f"Unknown character {e.args[0]!r}") from e

    def decode(self, ids):
        if len(ids) == 0:
            return ""
        ids = _ids(ids, len(self))
        if ids.ndim != 1:
            raise ValueError("Expected one sequence of token IDs.")
        return "".join(self.chars[i] for i in ids)


class GPT(nn.Module):
    """Causal decoder with learned token and absolute position embeddings."""

    def __init__(self, vocab_size, context_size=64, dim=64, num_heads=4,
                 num_layers=2, dropout=0., *, seed=None):
        super().__init__()
        if num_layers < 1:
            raise ValueError("At least one decoder block is required.")
        self.vocab_size = vocab_size
        self.context_size = context_size
        rng = np.random.default_rng(seed)
        self.token = nn.Embedding(vocab_size, dim, rng=rng)
        self.position = nn.Embedding(context_size, dim, rng=rng)
        self.dropout = nn.Dropout(dropout, rng=rng)
        self.blocks = [nn.TransformerBlock(dim, num_heads, dropout, rng=rng)
                       for _ in range(num_layers)]
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False, rng=rng)

    def forward(self, ids, padding_mask=None):
        """Return unnormalized logits (batch, time, vocab_size)."""
        ids = _ids(ids, self.vocab_size)
        if ids.ndim != 2 or not ids.size or ids.shape[1] > self.context_size:
            raise ValueError("Expected nonempty (batch, time) IDs within context_size.")
        valid = _valid_tokens(padding_mask, ids.shape)
        positions = np.maximum(valid.cumsum(axis=1) - 1, 0)
        x = self.dropout(self.token(ids) + self.position(positions))
        for block in self.blocks:
            x = block(x, padding_mask)
        return self.head(self.norm(x)) * valid[..., None]

    @no_grad()
    def generate(self, prompt, max_new_tokens, temperature=1., top_k=None, *, seed=None):
        """Return the prompt plus sampled tokens, using a sliding context."""
        ids = _ids(prompt, self.vocab_size)
        if ids.ndim not in (1, 2) or not ids.size:
            raise ValueError("Expected nonempty prompt of shape (time,) or (batch, time).")
        if not isinstance(max_new_tokens, (int, np.integer)) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer.")
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative.")
        k = self.vocab_size if top_k is None else top_k
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= self.vocab_size:
            raise ValueError("top_k must be between 1 and vocab_size.")
        rng = np.random.default_rng(seed)
        tokens = np.atleast_2d(ids).astype(np.int64)
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            for _ in range(max_new_tokens):
                logits = self(tokens[:, -self.context_size:]).data[:, -1, :]
                if temperature == 0 or k == 1:
                    next_ids = logits.argmax(axis=-1)
                else:
                    candidates = np.argpartition(logits, -k, axis=-1)[:, -k:]
                    scores = np.take_along_axis(logits, candidates, axis=-1)
                    weights = np.exp((scores - scores.max(axis=-1, keepdims=True)) / temperature)
                    probs = weights / weights.sum(axis=-1, keepdims=True)
                    next_ids = np.array([rng.choice(row, p=p) for row, p in zip(candidates, probs)])
                tokens = np.concatenate((tokens, next_ids[:, None]), axis=1)
        finally:
            for module, mode in modes:
                module.training = mode
        return tokens[0] if ids.ndim == 1 else tokens
