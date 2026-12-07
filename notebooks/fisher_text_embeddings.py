"""Frozen text embeddings of every Fisher turn, for fisher_meeting_followups.ipynb.

Usage (from notebooks/): python fisher_text_embeddings.py roberta-base
Writes checkpoints/meeting_followups/text_<short name>.npy: one row per turn, in the order of
fisher_followups.TurnTable (sorted by conversation and turn), float16. The output is derived from
the licensed transcripts, so it stays in the git-ignored checkpoints folder.

Each turn's embedding is the mean of the model's last hidden states over the turn's tokens.
"""
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import fisher_followups as F

MODELS = {
    "roberta-base": "FacebookAI/roberta-base",
    "distilroberta-base": "distilbert/distilroberta-base",
    "dialogpt-small": "microsoft/DialoGPT-small",
    "tod-bert": "TODBERT/TOD-BERT-JNT-V1",
}
MAX_TOKENS = 64          # 99% of turns have at most 49 words


def embed(short_name, batch_size=512):
    hub_name = MODELS[short_name]
    texts = F.table().turns["text"].fillna("").tolist()
    tokenizer = AutoTokenizer.from_pretrained(hub_name)
    gpt_style = tokenizer.pad_token is None              # DialoGPT: GPT-2 tokenizer, no padding token
    if gpt_style:
        tokenizer.pad_token = tokenizer.eos_token
        texts = [t + tokenizer.eos_token for t in texts]  # DialoGPT ends every utterance with <|endoftext|>
    model = AutoModel.from_pretrained(hub_name, torch_dtype=torch.bfloat16).to(F.device).eval()
    order = np.argsort([len(t) for t in texts])          # similar lengths together: little padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOKENS,
                            return_tensors="pt").to(F.device)
            hidden = model(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            out[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy().astype(np.float16)
            if i // batch_size % 500 == 0:
                print(f"{short_name}: {i:,}/{len(texts):,} turns, {time.time() - start:.0f}s", flush=True)
    np.save(F.CHECKPOINT_DIR / f"text_{short_name}.npy", out)
    print(f"{short_name}: done in {time.time() - start:.0f}s, shape {out.shape}", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        embed(name)
