"""Shared code for fisher_meeting_followups.ipynb (ideas from the last meeting with Prof. McNeill).

The Fisher data is licensed and lives in notebooks/data/fisher/, which is git-ignored. Text
embeddings and per-conversation test errors are derived from it, so they go to the git-ignored
checkpoints folder. Only metrics and training histories go to results/.

The notebook explains every choice; this module holds the code so experiments can be queued
from a script and the notebook can show the cached results.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from fisher_data import FEATURES, N_FEAT, load_turns, split_conversations
from imdb_data import BucketBatchSampler

SMOKE_TEST = os.environ.get("FISHER_SMOKE") == "1"
SPLIT_SEED = 0
SEEDS = [0, 1, 2]
LR = 3e-4                 # every model chose 3e-4 in the earlier notebooks
WARMUP_STEPS = 500
MAX_EPOCHS = 2 if SMOKE_TEST else 100
PATIENCE = 3
BATCH_SIZE = 32
BACKCHANNEL = {"yeah", "mhm", "right", "uh-huh", "um", "oh", "okay", "yes", "mm", "uh", "huh", "hm", "hmm", "wow",
               "really", "exactly", "sure", "yep", "no", "um-hum", "ah", "ok", "true", "[laughter]", "[noise]", "[laugh]"}
PRIOR_TURNS = 2          # running speaker statistics are shrunk toward the global mean / variance by 2 pseudo-turns

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
RESULTS_DIR = Path("checkpoints/meeting_followups_smoke" if SMOKE_TEST else "results/meeting_followups")
CHECKPOINT_DIR = Path("checkpoints/meeting_followups_smoke" if SMOKE_TEST else "checkpoints/meeting_followups")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------------
# Data: one row per turn, every derived feature computed once
# --------------------------------------------------------------------------------------------

def _shrunk_stats(z, missing, key, exclusive):
    """Mean and std of each speaker's turns, shrunk toward the global mean 0 and variance 1.

    exclusive=True uses only the speaker's *earlier* turns (no look-ahead); False uses all of them.
    With n measured turns: mean = sum / (n + k), var = (sum of squared deviations + k) / (n + k), k = PRIOR_TURNS.
    A speaker with no earlier turns gets mean 0 and std 1, i.e. the global standardization.
    """
    zf = np.where(missing, 0.0, z)
    count = (~missing).astype(np.float64)
    stacked = pd.DataFrame(np.hstack([zf, zf ** 2, count]))
    if exclusive:
        totals = stacked.groupby(key).cumsum().to_numpy() - stacked.to_numpy()
    else:
        totals = stacked.groupby(key).transform("sum").to_numpy()
    s1, s2, n = totals[:, :N_FEAT], totals[:, N_FEAT:2 * N_FEAT], totals[:, 2 * N_FEAT:]
    k = PRIOR_TURNS
    mean = s1 / (n + k)
    var = (s2 - 2 * mean * s1 + n * mean ** 2 + k) / (n + k)
    return mean, np.sqrt(var)


class TurnTable:
    """Every turn of the corpus, sorted by conversation and turn, with the derived per-turn blocks."""

    def __init__(self, path="data/fisher/fisher_data_simple.csv"):
        turns = load_turns(path)
        train_ids, val_ids, test_ids = split_conversations(turns.conv_id.unique(), seed=SPLIT_SEED)
        if SMOKE_TEST:
            train_ids, val_ids, test_ids = (set(sorted(ids)[:n]) for ids, n in [(train_ids, 400), (val_ids, 100), (test_ids, 100)])
            turns = turns[turns.conv_id.isin(train_ids | val_ids | test_ids)].reset_index(drop=True)
        self.turns, self.ids = turns, {"train": train_ids, "val": val_ids, "test": test_ids}

        raw = turns[FEATURES].to_numpy(np.float64)
        is_train = turns.conv_id.isin(train_ids).to_numpy()
        self.mean, self.std = np.nanmean(raw[is_train], 0), np.nanstd(raw[is_train], 0, ddof=1)
        z = (raw - self.mean) / self.std
        missing = np.isnan(z)
        conv = turns.conv_id.to_numpy()
        side_a = (turns.side == "A").to_numpy()
        first = np.r_[True, conv[1:] != conv[:-1]]
        key = conv * 2 + side_a                                      # one key per speaker (conversation side)

        prev_z = np.vstack([np.full((1, N_FEAT), np.nan), z[:-1]])
        prev_z[first] = np.nan
        prev_side = np.r_[False, side_a[:-1]]
        turn_type = np.where(first, 0, np.where(prev_side == side_a, 1, 2))   # 0 first, 1 same speaker, 2 change

        run_mean, run_std = _shrunk_stats(z, missing, key, exclusive=True)
        full_mean, full_std = _shrunk_stats(z, missing, key, exclusive=False)

        # Gender is not in the data. Proxy: a 2-component Gaussian mixture on each speaker's average log pitch
        # (fit on training speakers); the component with the higher mean is labeled "higher voice".
        from sklearn.mixture import GaussianMixture
        speaker_pitch = pd.Series(raw[:, 0]).groupby(key).transform("mean").to_numpy()
        train_speakers = pd.DataFrame({"key": key[is_train], "pitch": speaker_pitch[is_train]}).drop_duplicates("key")
        gmm = GaussianMixture(2, random_state=0).fit(train_speakers[["pitch"]].dropna().to_numpy())
        high = int(np.argmax(gmm.means_[:, 0]))
        has_pitch = ~np.isnan(speaker_pitch)
        gender = np.full(len(turns), 0.5)                            # speaker with no measured pitch at all: unknown
        gender[has_pitch] = (gmm.predict(speaker_pitch[has_pitch, None]) == high).astype(float)
        self.gmm, self.gender_share = gmm, float(np.mean(gender[is_train] == 1))
        gender_z = np.empty_like(z)
        for g in (0.0, 0.5, 1.0):
            rows = gender == g
            ref = rows & is_train
            if rows.any():
                gm, gs = np.nanmean(raw[ref], 0), np.nanstd(raw[ref], 0, ddof=1)
                gender_z[rows] = (raw[rows] - gm) / gs

        # Simple word statistics, as a control for what text embeddings add: length and whether the turn is only a backchannel.
        words = turns["text"].fillna("").str.split()
        n_words = words.str.len().to_numpy()
        backchannel = words.map(lambda w: len(w) > 0 and all(x in BACKCHANNEL for x in w)).to_numpy()
        word_stats = np.stack([np.log1p(n_words), n_words == 0, backchannel], 1).astype(np.float32)

        nz = lambda a: np.nan_to_num(a, nan=0.0).astype(np.float32)
        self.missing = missing
        self.turn_type = turn_type
        self.blocks = {                                              # describe the turn itself (used for input rows)
            "z": nz(z),
            "flags": missing.astype(np.float32),
            "side": np.stack([side_a, ~side_a], 1).astype(np.float32),
            "delta": nz(z - prev_z),                                 # change from the previous turn
            "spk_norm": nz((z - run_mean) / run_std),                # relative to the speaker's own earlier turns
            "spk_mean": nz(run_mean),
            "gender": gender[:, None].astype(np.float32),
            "gender_z": nz(gender_z),
            "full_norm": nz((z - full_mean) / full_std),             # relative to all of the speaker's turns (look-ahead)
            "words": word_stats,
        }
        self.next_blocks = {                                         # describe the turn to be predicted
            "next_type": np.eye(3, dtype=np.float32)[turn_type],
            "next_gender": gender[:, None].astype(np.float32),
            "next_spk_mean": nz(run_mean),                           # next speaker's own average so far
        }
        self.targets = {"z": z, "full_norm": (z - full_mean) / full_std}
        self.offsets = {"last": nz(prev_z), "next_spk_mean": nz(run_mean)}
        bounds = np.flatnonzero(np.diff(conv)) + 1
        self.spans = list(zip(np.r_[0, bounds], np.r_[bounds, len(turns)]))
        self.span_conv = conv[np.r_[0, bounds]]
        self.text = {}

    def start_row(self, names):
        return np.concatenate([np.ones(N_FEAT) if n == "flags" else np.zeros(self.blocks[n].shape[1]) for n in names]).astype(np.float32)


class Conversation:
    def __init__(self, **tensors):
        self.__dict__.update({k: torch.from_numpy(v) for k, v in tensors.items()})

    def __len__(self):
        return len(self.targets)


def build_split(table, cond, split):
    inputs = np.hstack([table.blocks[n] for n in cond["inputs"]])
    nexts = np.hstack([table.next_blocks[n] for n in cond.get("next", [])]) if cond.get("next") else None
    target = table.targets[cond.get("target", "z")]
    offset = table.offsets[cond["offset"]] if cond.get("offset") else None
    start = table.start_row(cond["inputs"])
    ids = table.ids[split]
    spans = [(s, e) for (s, e), cid in zip(table.spans, table.span_conv) if cid in ids]
    text_rows = cond.get("text_rows", "input")
    if text_rows == "shuffled":                                      # control: words from a different conversation
        partner = np.random.default_rng(0).permutation(len(spans))
    out = []
    for i, (s, e) in enumerate(spans):
        x = np.vstack([start, inputs[s:e - 1]])
        if nexts is not None:
            x = np.hstack([x, nexts[s:e]])
        t = target[s:e]
        row = np.r_[-1, np.arange(s, e - 1)]                         # corpus row of each input turn (-1 = start turn)
        if text_rows == "target":                                    # leakage check: the words of the turn being predicted
            row = np.arange(s, e)
        elif text_rows == "shuffled":
            ps, pe = spans[partner[i]]
            row = np.r_[-1, ps + np.arange(e - s - 1) % (pe - ps)]     # partner's turns in order, wrapped if it is shorter
        out.append(Conversation(
            inputs=x,
            targets=np.nan_to_num(t, nan=0.0).astype(np.float32),
            observed=~np.isnan(t),
            turn_type=table.turn_type[s:e].astype(np.int64),
            offset=(offset[s:e] if offset is not None else np.zeros((e - s, N_FEAT), np.float32)),
            row=row.astype(np.int64),
        ))
    return out


class ListDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(text_table=None):
    def collate(batch):
        size, max_len = len(batch), max(len(c) for c in batch)
        out = {
            "inputs": torch.zeros(size, max_len, batch[0].inputs.shape[1]),
            "targets": torch.zeros(size, max_len, N_FEAT),
            "observed": torch.zeros(size, max_len, N_FEAT, dtype=torch.bool),
            "offset": torch.zeros(size, max_len, N_FEAT),
            "turn_type": torch.full((size, max_len), -1, dtype=torch.long),
            "row": torch.full((size, max_len), -1, dtype=torch.long),
        }
        for i, c in enumerate(batch):
            n = len(c)
            for k in ("inputs", "targets", "observed", "offset", "turn_type", "row"):
                out[k][i, :n] = getattr(c, k)
        if text_table is not None:
            rows = out["row"]
            out["text"] = text_table[rows.clamp(min=0)].float() * (rows >= 0).unsqueeze(-1)
        return out
    return collate


# --------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------

def causal_mask(length, device):
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)


class Encoder(nn.Module):
    """Projects each input turn to the model size; optionally adds a text embedding and a causal 1D convolution."""

    def __init__(self, d_in, dim, text_dim=0, conv_kernel=0):
        super().__init__()
        self.out_features = dim
        self.proj = nn.Linear(d_in, dim)
        self.text = nn.Sequential(nn.Dropout(0.1), nn.Linear(text_dim, dim)) if text_dim else None
        self.conv = nn.Conv1d(dim, dim, conv_kernel) if conv_kernel else None

    def forward(self, batch):
        x = self.proj(batch["inputs"])
        if self.text is not None:
            x = x + self.text(batch["text"])
        if self.conv is not None:
            k = self.conv.kernel_size[0]
            y = self.conv(nn.functional.pad(x.transpose(1, 2), (k - 1, 0))).transpose(1, 2)   # left padding only: causal
            x = x + nn.functional.gelu(y)
        return x


class GRUModel(nn.Module):
    def __init__(self, encoder, hidden=128, attention=False, dropout=0.1):
        super().__init__()
        self.encoder, self.attention = encoder, attention
        self.gru = nn.GRU(encoder.out_features, hidden, batch_first=True)
        if attention:
            self.W = nn.Linear(hidden, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden if attention else hidden, N_FEAT)

    def forward(self, batch):
        h, _ = self.gru(self.encoder(batch))
        if self.attention:
            scores = h @ self.W(h).transpose(1, 2) / math.sqrt(h.shape[-1])
            scores = scores.masked_fill(causal_mask(h.shape[1], h.device), -math.inf)
            h = torch.cat([h, torch.softmax(scores, dim=-1) @ h], dim=-1)
        return self.head(self.dropout(h))


class Block(nn.Module):
    def __init__(self, dim, heads, ff_dim, dropout):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.attn_dropout, self.dropout = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, bias):
        size, length, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(size, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.head_dim) + bias
        weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        attended = (weights.to(v.dtype) @ v).transpose(1, 2).reshape(size, length, dim)
        x = x + self.dropout(self.out(attended))
        return x + self.dropout(self.ff(self.norm2(x)))


class Transformer(nn.Module):
    """Causal pre-LN transformer; ALiBi or sinusoidal positions (same as the earlier notebooks)."""

    def __init__(self, encoder, alibi=True, layers=4, heads=4, dropout=0.1, max_len=1024):
        super().__init__()
        dim = encoder.out_features
        self.encoder, self.alibi, self.heads = encoder, alibi, heads
        self.blocks = nn.ModuleList([Block(dim, heads, 2 * dim, dropout) for _ in range(layers)])
        self.norm, self.dropout, self.head = nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, N_FEAT)
        self.register_buffer("slopes", torch.tensor([2.0 ** (-8 * (h + 1) / heads) for h in range(heads)]))
        position = torch.arange(max_len).unsqueeze(1)
        freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * freq), torch.cos(position * freq)
        self.register_buffer("positions", pe)

    def forward(self, batch):
        x = self.encoder(batch)
        length = x.shape[1]
        if not self.alibi:
            x = x + self.positions[:length]
        x = self.dropout(x)
        index = torch.arange(length, device=x.device)
        bias = torch.zeros(length, length, device=x.device).masked_fill(causal_mask(length, x.device), -math.inf)
        bias = bias.expand(1, self.heads, length, length)
        if self.alibi:
            distance = (index.unsqueeze(1) - index.unsqueeze(0)).clamp(min=0).float()
            bias = bias - self.slopes.view(1, -1, 1, 1) * distance
        for block in self.blocks:
            x = block(x, bias)
        return self.head(self.norm(x))


def build_model(model, d_in, text_dim=0):
    """model: "GRU", "GRU + attention", "transformer", "transformer + ALiBi", optionally with " + conv<k>"."""
    conv = 0
    if " + conv" in model:
        model, conv = model.split(" + conv")[0], int(model.split(" + conv")[1])
    if model == "GRU":
        return GRUModel(Encoder(d_in, 128, text_dim, conv), hidden=256)
    if model == "GRU + attention":
        return GRUModel(Encoder(d_in, 128, text_dim, conv), hidden=128, attention=True)
    if model == "transformer":
        return Transformer(Encoder(d_in, 256, text_dim, conv), alibi=False)
    if model == "transformer + ALiBi":
        return Transformer(Encoder(d_in, 256, text_dim, conv), alibi=True)
    raise ValueError(model)


# --------------------------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------------------------

_TABLE = None
_SPLITS = {}


def table():
    global _TABLE
    if _TABLE is None:
        _TABLE = TurnTable()
    return _TABLE


def text_table(name):
    """Frozen turn embeddings, each dimension z-scored with training-split statistics.

    Without this, a few very large dimensions (GPT-2 style models such as DialoGPT have some) would
    dominate the linear projection, and the encoders would not be compared on equal terms.
    """
    t = table()
    if name.endswith(" raw"):
        name, raw = name[:-4], True
    else:
        raw = False
    key = name + (" raw" if raw else "")
    if key not in t.text:
        emb = np.load(CHECKPOINT_DIR / f"text_{name}.npy")
        if not raw:
            is_train = t.turns.conv_id.isin(t.ids["train"]).to_numpy()
            sample = emb[is_train][::10].astype(np.float32)          # every 10th training turn is plenty for the stats
            mean, std = sample.mean(0), sample.std(0)
            for i in range(0, len(emb), 200_000):
                emb[i:i + 200_000] = ((emb[i:i + 200_000].astype(np.float32) - mean) / std).astype(np.float16)
        t.text[key] = torch.from_numpy(emb)
    return t.text[key]


def splits_for(cond):
    key = json.dumps({k: cond.get(k) for k in ("inputs", "next", "target", "offset", "text_rows")}, sort_keys=True)
    if key not in _SPLITS:
        _SPLITS.clear()
        _SPLITS[key] = {s: build_split(table(), cond, s) for s in ("train", "val", "test")}
    return _SPLITS[key]


def make_loader(cond, split, shuffle, seed=0):
    conversations = splits_for(cond)[split]
    sampler = BucketBatchSampler([len(c) for c in conversations], BATCH_SIZE, shuffle=shuffle, drop_last=False, seed=seed)
    text = text_table(cond["text"]) if cond.get("text") else None
    return DataLoader(ListDataset(conversations), batch_sampler=sampler, collate_fn=make_collate(text))


def autocast():
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=USE_BF16)


def to_device(batch):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def predict(model, batch):
    with autocast():
        out = model(batch)
    return out.float() + batch["offset"]


def per_conversation_errors(model, loader):
    """Squared error and count per conversation: all turns, same-speaker turns, speaker-change turns."""
    out = {k: [] for k in ("sse_all", "n_all", "sse_same", "n_same", "sse_change", "n_change")}
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch)
            err = (predict(model, batch) - batch["targets"]) ** 2
            for kind, mask in [("all", batch["turn_type"] >= 0), ("same", batch["turn_type"] == 1), ("change", batch["turn_type"] == 2)]:
                m = batch["observed"] & mask.unsqueeze(-1)
                out[f"sse_{kind}"].append((err * m).sum(dim=(1, 2)).cpu())
                out[f"n_{kind}"].append(m.sum(dim=(1, 2)).cpu())
    return {k: torch.cat(v).double().numpy() for k, v in out.items()}


def evaluate(model, loader):
    e = per_conversation_errors(model, loader)
    return float(e["sse_all"].sum() / e["n_all"].sum())


def slug(cond_name, model, seed):
    clean = lambda s: s.replace(" + ", "_").replace(" ", "-")
    return f"{clean(cond_name)}__{clean(model)}__seed{seed}"


def train(cond, model_name, seed, lr=LR, weight_decay=0.0, dropout=None):
    torch.manual_seed(seed)
    d_in = splits_for(cond)["train"][0].inputs.shape[1]
    text_dim = text_table(cond["text"]).shape[1] if cond.get("text") else 0
    model = build_model(model_name, d_in, text_dim).to(device)
    optimizer = (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if weight_decay
                 else torch.optim.Adam(model.parameters(), lr=lr))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / WARMUP_STEPS))
    train_loader = make_loader(cond, "train", True, seed=seed)
    val_loader = make_loader(cond, "val", False)
    history, best = [], (math.inf, None, 0)
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()
        model.train()
        sse, count = 0.0, 0.0
        for batch in train_loader:
            batch = to_device(batch)
            squared = (predict(model, batch) - batch["targets"]) ** 2 * batch["observed"]
            loss = squared.sum() / batch["observed"].sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            sse += squared.detach().sum().item()
            count += batch["observed"].sum().item()
        model.eval()
        val = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train": sse / count, "val": val, "seconds": time.time() - start})
        if val < best[0]:
            best = (val, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        elif epoch - best[2] >= PATIENCE:
            break
    model.load_state_dict(best[1])
    return model.eval(), history, best[2]


def run(cond, model_name, seed):
    """Trains (or loads the cached result of) one model on one condition with one seed."""
    name = slug(cond["name"], model_name, seed)
    path = RESULTS_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    start = time.time()
    model, history, best_epoch = train(cond, model_name, seed)
    errors = per_conversation_errors(model, make_loader(cond, "test", False))
    np.savez(CHECKPOINT_DIR / f"{name}_test.npz", **errors)
    record = {
        "condition": cond["name"], "model": model_name, "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best epoch": best_epoch, "epochs run": len(history), "minutes": (time.time() - start) / 60,
        "val MSE": history[best_epoch - 1]["val"],
        "test MSE": float(errors["sse_all"].sum() / errors["n_all"].sum()),
        "test MSE same speaker": float(errors["sse_same"].sum() / errors["n_same"].sum()),
        "test MSE speaker change": float(errors["sse_change"].sum() / errors["n_change"].sum()),
        "target space": cond.get("target", "z"), "history": history,
    }
    path.write_text(json.dumps(record, indent=1))
    print(f"  -> {cond['name']} | {model_name} | seed {seed}: val {record['val MSE']:.4f} test {record['test MSE']:.4f} "
          f"(best epoch {best_epoch}, {record['minutes']:.1f} min)", flush=True)
    return record


def test_errors(cond_name, model_name, seeds=SEEDS):
    """Per-conversation test errors averaged over seeds (sse) and the matching counts."""
    loaded = [np.load(CHECKPOINT_DIR / f"{slug(cond_name, model_name, s)}_test.npz") for s in seeds]
    return np.mean([e["sse_all"] for e in loaded], axis=0), loaded[0]["n_all"]


def paired_bootstrap(a, b, n_resamples=1000, seed=0):
    """MSE(a) - MSE(b) over test conversations, with a 95% percentile interval. a, b = (sse, count)."""
    (sa, n), (sb, _) = a, b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_resamples, len(n)))
    diff = sa[idx].sum(1) / n[idx].sum(1) - sb[idx].sum(1) / n[idx].sum(1)
    low, high = np.percentile(diff, [2.5, 97.5])
    return sa.sum() / n.sum() - sb.sum() / n.sum(), low, high


# --------------------------------------------------------------------------------------------
# Conditions: which blocks go in, what is predicted
# --------------------------------------------------------------------------------------------

BASE = ["z", "flags", "side"]
NEXT = ["next_type"]
CONDITIONS = {c["name"]: c for c in [
    # speech features only (who speaks next is unknown)
    {"name": "base", "inputs": BASE},
    {"name": "delta added", "inputs": BASE + ["delta"]},
    {"name": "delta instead", "inputs": ["delta", "flags", "side"]},
    {"name": "delta target", "inputs": BASE, "offset": "last"},
    {"name": "delta added, delta target", "inputs": BASE + ["delta"], "offset": "last"},
    {"name": "speaker-normalized added", "inputs": BASE + ["spk_norm", "spk_mean"]},
    {"name": "speaker-normalized instead", "inputs": ["spk_norm", "flags", "side"]},
    {"name": "gender added", "inputs": BASE + ["gender"]},
    {"name": "gender-normalized instead", "inputs": ["gender_z", "flags", "side", "gender"]},
    {"name": "full-conversation speaker normalization", "inputs": ["full_norm", "flags", "side"], "target": "full_norm"},
    # who speaks next is known
    {"name": "next", "inputs": BASE, "next": NEXT},
    {"name": "next, delta added", "inputs": BASE + ["delta"], "next": NEXT},
    {"name": "next, delta target", "inputs": BASE, "next": NEXT, "offset": "last"},
    {"name": "next, speaker-normalized added", "inputs": BASE + ["spk_norm", "spk_mean"], "next": NEXT + ["next_spk_mean"]},
    {"name": "next, speaker-relative target", "inputs": BASE + ["spk_norm", "spk_mean"], "next": NEXT + ["next_spk_mean"],
     "offset": "next_spk_mean"},
    {"name": "next, gender added", "inputs": BASE + ["gender"], "next": NEXT + ["next_gender"]},
]}
for _text in ("roberta-base", "distilroberta-base", "dialogpt-small", "tod-bert"):
    CONDITIONS[f"text {_text}"] = {"name": f"text {_text}", "inputs": BASE, "text": _text}
    CONDITIONS[f"next, text {_text}"] = {"name": f"next, text {_text}", "inputs": BASE, "next": NEXT, "text": _text}
CONDITIONS["text roberta-base raw"] = {"name": "text roberta-base raw", "inputs": BASE, "text": "roberta-base raw"}
CONDITIONS["next, text roberta-base raw"] = {"name": "next, text roberta-base raw", "inputs": BASE, "next": NEXT, "text": "roberta-base raw"}
# DialoGPT fed the conversation as it was trained (fisher_text_embeddings_contextual.py)
CONDITIONS["text dialogpt-small-ctx"] = {"name": "text dialogpt-small-ctx", "inputs": BASE, "text": "dialogpt-small-ctx"}
CONDITIONS["next, text dialogpt-small-ctx"] = {"name": "next, text dialogpt-small-ctx", "inputs": BASE, "next": NEXT, "text": "dialogpt-small-ctx"}
CONDITIONS["text dialogpt-small-ctx raw"] = {"name": "text dialogpt-small-ctx raw", "inputs": BASE, "text": "dialogpt-small-ctx raw"}
CONDITIONS["next, text dialogpt-small-ctx raw"] = {"name": "next, text dialogpt-small-ctx raw", "inputs": BASE, "next": NEXT, "text": "dialogpt-small-ctx raw"}
CONDITIONS["text dialogpt-small-ctx-mean raw"] = {"name": "text dialogpt-small-ctx-mean raw", "inputs": BASE, "text": "dialogpt-small-ctx-mean raw"}
CONDITIONS["next, text dialogpt-small-ctx-mean raw"] = {"name": "next, text dialogpt-small-ctx-mean raw", "inputs": BASE, "next": NEXT, "text": "dialogpt-small-ctx-mean raw"}
CONDITIONS["text dialogpt-small-ctx-mean"] = {"name": "text dialogpt-small-ctx-mean", "inputs": BASE, "text": "dialogpt-small-ctx-mean"}
CONDITIONS["next, text dialogpt-small-ctx-mean"] = {"name": "next, text dialogpt-small-ctx-mean", "inputs": BASE, "next": NEXT, "text": "dialogpt-small-ctx-mean"}
CONDITIONS["text roberta-base, shuffled across conversations"] = {
    "name": "text roberta-base, shuffled across conversations", "inputs": BASE, "text": "roberta-base", "text_rows": "shuffled"}
CONDITIONS["text roberta-base, target turn (leak check)"] = {
    "name": "text roberta-base, target turn (leak check)", "inputs": BASE, "text": "roberta-base", "text_rows": "target"}
CONDITIONS["word count + backchannel"] = {"name": "word count + backchannel", "inputs": BASE + ["words"]}
CONDITIONS["next, word count + backchannel"] = {"name": "next, word count + backchannel", "inputs": BASE + ["words"], "next": NEXT}
