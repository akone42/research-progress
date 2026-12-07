"""Contextual turn embeddings from a causal dialogue model, fed the conversation the way it was trained.

Usage (from notebooks/): python fisher_text_embeddings_contextual.py dialogpt-small
Writes checkpoints/meeting_followups/text_<short name>-ctx-mean.npy: one row per turn, in the order of
fisher_followups.TurnTable, float16. Derived from the licensed transcripts, so it stays in the
git-ignored checkpoints folder.

DialoGPT was trained on conversations written as  turn<|endoftext|>turn<|endoftext|>turn<|endoftext|>...
Each conversation is fed that way. A turn's embedding is the mean of the last hidden states over the
turn's own tokens, including its closing <|endoftext|> ("-ctx-mean"). The model reads left to right, so
those states have seen this turn and the earlier ones, never a later turn: no look-ahead.

The first version ("-ctx") used only the state at the closing <|endoftext|>. That state turned out to
carry little about the turn itself (a linear probe recovers the turn's word count with R^2 0.12, against
0.71 for the mean over the turn), so the mean is the read-out used.

Conversations are longer than the model's 1,024-token window, so they are read in windows of 1,024
tokens that start every 512 tokens. A turn's embedding is taken from the window in which it falls in
the second half, so every turn sees at least 512 tokens (dozens of turns) of the conversation before it,
and the first turns see everything before them.
"""
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import fisher_followups as F

MODELS = {"dialogpt-small": "microsoft/DialoGPT-small", "dialogpt-medium": "microsoft/DialoGPT-medium"}
MAX_TURN_TOKENS = 64     # same cap per turn as the per-turn embeddings
WINDOW, STRIDE = 1024, 512


def windows(t, tokens, eos):
    """Yield (token ids, first and last token position of each turn to keep, the turn rows they belong to)."""
    for s, e in t.spans:
        ids, begins, ends = [], [], []
        for r in range(s, e):
            begins.append(len(ids))
            ids.extend(tokens[r][:MAX_TURN_TOKENS])
            ids.append(eos)
            ends.append(len(ids) - 1)
        ids, begins, ends, rows = np.array(ids), np.array(begins), np.array(ends), np.arange(s, e)
        start = 0
        while True:
            low = start if start == 0 else start + (WINDOW - STRIDE)        # first window keeps everything
            keep = (ends >= low) & (ends < start + WINDOW)
            if keep.any():
                yield ids[start:start + WINDOW], begins[keep] - start, ends[keep] - start, rows[keep]
            if start + WINDOW >= len(ids):
                break
            start += STRIDE


def embed(short_name, batch_size=16):
    hub_name = MODELS[short_name]
    t = F.table()
    tokenizer = AutoTokenizer.from_pretrained(hub_name)
    tokens = tokenizer(t.turns["text"].fillna("").tolist(), add_special_tokens=False)["input_ids"]
    model = AutoModel.from_pretrained(hub_name, torch_dtype=torch.bfloat16).to(F.device).eval()
    out = np.zeros((len(t.turns), model.config.hidden_size), dtype=np.float16)
    filled = np.zeros(len(t.turns), dtype=bool)
    start, batch = time.time(), []

    def flush():
        width = max(len(w[0]) for w in batch)
        ids = torch.full((len(batch), width), tokenizer.eos_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (w, _, _, _) in enumerate(batch):
            ids[i, :len(w)], mask[i, :len(w)] = torch.from_numpy(w), 1
        hidden = model(input_ids=ids.to(F.device), attention_mask=mask.to(F.device)).last_hidden_state.float().cpu()
        for i, (_, begins, ends, rows) in enumerate(batch):
            out[rows] = np.stack([hidden[i, b:e + 1].mean(0).numpy() for b, e in zip(begins, ends)]).astype(np.float16)
            filled[rows] = True
        batch.clear()

    with torch.no_grad():
        for n, w in enumerate(windows(t, tokens, tokenizer.eos_token_id)):
            batch.append(w)
            if len(batch) == batch_size:
                flush()
            if n % 20_000 == 0:
                print(f"{short_name}: {n:,} windows, {filled.sum():,}/{len(filled):,} turns, {time.time() - start:.0f}s", flush=True)
        if batch:
            flush()
    assert filled.all()
    np.save(F.CHECKPOINT_DIR / f"text_{short_name}-ctx-mean.npy", out)
    print(f"{short_name}: done in {time.time() - start:.0f}s, shape {out.shape}", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        embed(name)
