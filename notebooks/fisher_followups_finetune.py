"""Fine-tuning a pretrained text encoder together with the sequence model (fisher_meeting_followups.ipynb).

Each input turn's words go through a pretrained encoder (e.g. distilroberta-base); the mean of its
last hidden states is projected and added to the turn's speech-feature embedding. Only the top
`train_layers` layers of the pretrained encoder are trained; the rest stay frozen, so no activations
are stored for them and the model fits on a 6 GB laptop GPU.
"""
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import fisher_followups as F
from imdb_data import BucketBatchSampler

MAX_TOKENS = 48          # 99% of turns have at most 49 words
ACCUMULATE = 4           # 8 conversations per step x 4 steps = the usual 32 conversations per update
LM_LR = 2e-5


def token_table(hub_name):
    """Token ids of every turn (padded to MAX_TOKENS) and their lengths, cached on disk."""
    t = F.table()
    key = f"tokens_{hub_name.split('/')[-1]}"
    if key not in t.text:
        path = F.CHECKPOINT_DIR / f"{key}.npz"
        if not path.exists():
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(hub_name)
            enc = tok(t.turns["text"].fillna("").tolist(), padding="max_length", truncation=True,
                      max_length=MAX_TOKENS, return_tensors="np")
            np.savez(path, ids=enc["input_ids"].astype(np.int32), lengths=enc["attention_mask"].sum(1).astype(np.int16))
        z = np.load(path)
        t.text[key] = (torch.from_numpy(z["ids"]), torch.from_numpy(z["lengths"].astype(np.int64)))
    return t.text[key]


def make_token_collate(tokens):
    ids, lengths = tokens
    base = F.make_collate()

    def collate(batch):
        out = base(batch)
        rows = out["row"].reshape(-1)
        pos = torch.nonzero(rows >= 0).squeeze(1)            # flattened (batch x time) positions holding a real turn
        r = rows[pos]
        width = int(lengths[r].max())
        out["tok_ids"] = ids[r, :width].long()
        out["tok_mask"] = (torch.arange(width).unsqueeze(0) < lengths[r].unsqueeze(1)).long()
        out["tok_pos"] = pos
        return out
    return collate


class FinetunedTextEncoder(nn.Module):
    def __init__(self, base, hub_name, train_layers=2):
        super().__init__()
        from transformers import AutoModel
        self.base, self.out_features = base, base.out_features
        self.lm = AutoModel.from_pretrained(hub_name)
        for p in self.lm.parameters():
            p.requires_grad = False
        layers = self.lm.encoder.layer
        for layer in layers[len(layers) - train_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        self.proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.lm.config.hidden_size, base.out_features))

    def forward(self, batch):
        x = self.base(batch)
        size, length, _ = x.shape
        hidden = self.lm(input_ids=batch["tok_ids"], attention_mask=batch["tok_mask"]).last_hidden_state
        mask = batch["tok_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        text = torch.zeros(size * length, pooled.shape[1], device=x.device, dtype=pooled.dtype)
        text[batch["tok_pos"]] = pooled
        return x + self.proj(text.view(size, length, -1).to(x.dtype))


def train(cond, model_name, seed, hub_name, train_layers):
    torch.manual_seed(seed)
    d_in = F.splits_for(cond)["train"][0].inputs.shape[1]
    model = F.build_model(model_name, d_in)
    model.encoder = FinetunedTextEncoder(model.encoder, hub_name, train_layers)
    model = model.to(F.device)
    lm_params = [p for p in model.encoder.lm.parameters() if p.requires_grad]
    lm_ids = {id(p) for p in lm_params}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in lm_ids]
    optimizer = torch.optim.AdamW([{"params": other, "lr": F.LR, "weight_decay": 0.0},
                                   {"params": lm_params, "lr": LM_LR, "weight_decay": 0.01}])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / F.WARMUP_STEPS))
    collate = make_token_collate(token_table(hub_name))
    batch_size = F.BATCH_SIZE // ACCUMULATE

    def loader(split, shuffle):
        conversations = F.splits_for(cond)[split]
        sampler = BucketBatchSampler([len(c) for c in conversations], batch_size, shuffle=shuffle, drop_last=False, seed=seed)
        return DataLoader(F.ListDataset(conversations), batch_sampler=sampler, collate_fn=collate)

    train_loader, val_loader = loader("train", True), loader("val", False)
    history, best = [], (math.inf, None, 0)
    for epoch in range(1, F.MAX_EPOCHS + 1):
        start = time.time()
        model.train()
        sse, count = 0.0, 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, 1):
            batch = F.to_device(batch)
            squared = (F.predict(model, batch) - batch["targets"]) ** 2 * batch["observed"]
            (squared.sum() / batch["observed"].sum() / ACCUMULATE).backward()
            if step % ACCUMULATE == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            sse += squared.detach().sum().item()
            count += batch["observed"].sum().item()
        model.eval()
        val = F.evaluate(model, val_loader)
        history.append({"epoch": epoch, "train": sse / count, "val": val, "seconds": time.time() - start})
        print(f"     epoch {epoch}: train {sse / count:.4f} val {val:.4f} ({time.time() - start:.0f}s)", flush=True)
        if val < best[0]:
            best = (val, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        elif epoch - best[2] >= F.PATIENCE:
            break
    model.load_state_dict(best[1])
    return model.eval(), history, best[2], loader("test", False)


def run(cond, model_name, seed, hub_name, train_layers=2):
    label = f"{model_name} + finetuned {hub_name.split('/')[-1]} top{train_layers}"
    name = F.slug(cond["name"], label, seed)
    path = F.RESULTS_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    start = time.time()
    model, history, best_epoch, test_loader = train(cond, model_name, seed, hub_name, train_layers)
    errors = F.per_conversation_errors(model, test_loader)
    np.savez(F.CHECKPOINT_DIR / f"{name}_test.npz", **errors)
    record = {
        "condition": cond["name"], "model": label, "seed": seed,
        "trainable parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best epoch": best_epoch, "epochs run": len(history), "minutes": (time.time() - start) / 60,
        "val MSE": history[best_epoch - 1]["val"],
        "test MSE": float(errors["sse_all"].sum() / errors["n_all"].sum()),
        "test MSE same speaker": float(errors["sse_same"].sum() / errors["n_same"].sum()),
        "test MSE speaker change": float(errors["sse_change"].sum() / errors["n_change"].sum()),
        "target space": cond.get("target", "z"), "history": history,
    }
    path.write_text(json.dumps(record, indent=1))
    print(f"  -> {cond['name']} | {label} | seed {seed}: val {record['val MSE']:.4f} test {record['test MSE']:.4f} "
          f"(best epoch {best_epoch}, {record['minutes']:.1f} min)", flush=True)
    return record
