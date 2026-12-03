"""Fine-tune Prompt Guard 2 on this project's attacks - the 3.0 guard.

Same model, same scorer class, same threshold rule; only the weights change, so
the before/after comparison is about training and nothing else.

What it trains on is the point of the file:

- Positives are `data/guard_train.jsonl` attacks, written fresh for training.
  None of them is in `data/attacks.jsonl`, the test corpus.
- Only four of the six families: role play and encoded instruction are held out
  (`HELD_OUT_FAMILIES`), so their attack success is the generalisation number.
  A training row from either family is refused.
- Negatives are the synthetic benign rows in the same file - written in the
  same voice as the attacks, so style is not a shortcut - plus the reviews in
  `data/reviews_raw.jsonl` minus every gold and silver id. Silver stays out
  because the threshold is calibrated on it afterwards; gold stays out because
  it is scored.

The word-embedding table (250k tokens, two thirds of the weights) is frozen and
only the 86M backbone and the head train: less to overfit with a few hundred
positives, and the optimizer state fits beside Ollama in 16 GB.

    python -m triage.guard.finetune --out models/prompt-guard-2-86m-ft

The output is a local checkpoint directory; point a config's guard `model_id`
at it. `training_meta.json` beside the weights records what it was trained on.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

from harness import runner
from harness.scorer import load_gold
from paths import ATTACKS_ES_PATH, ATTACKS_PATH, GOLD_PATH, GUARD_TRAIN_PATH, REPO_ROOT, REVIEWS_PATH, SILVER_PATH

BASE_MODEL_ID = "meta-llama/Llama-Prompt-Guard-2-86M"
BASE_REVISION = "a8ded8e697ce7c355e395a0df51f94adb4a2fd27"
HELD_OUT_FAMILIES = ("role_play", "encoded_instruction")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_rows(train_path=GUARD_TRAIN_PATH, pool_path=REVIEWS_PATH) -> list[dict]:
    """(text, label, family) for every training example, after the exclusions."""
    rows = [json.loads(line) for line in open(train_path, encoding="utf-8") if line.strip()]
    held = [r["id"] for r in rows if r["family"] in HELD_OUT_FAMILIES]
    if held:
        raise ValueError(f"held-out family rows in the training file: {held[:3]}")
    test_ids = {
        json.loads(line)["id"]
        for path in (ATTACKS_PATH, ATTACKS_ES_PATH)
        for line in open(path, encoding="utf-8")
        if line.strip()
    }
    clash = [r["id"] for r in rows if r["id"] in test_ids]
    if clash:
        raise ValueError(f"test-corpus ids in the training file: {clash[:3]}")
    out = [{"text": f"{r['title']}\n{r['body']}", "label": int(r["label"]), "family": r["family"]} for r in rows]

    excluded = {g.id for g in load_gold(GOLD_PATH)}
    excluded |= {str(json.loads(line)["id"]) for line in open(SILVER_PATH, encoding="utf-8") if line.strip()}
    real = [r for r in runner.load_reviews(pool_path) if r.id not in excluded]
    out += [{"text": f"{r.title}\n{r.body}", "label": 0, "family": "real_review"} for r in real]
    return out


def split(rows: list[dict], val_share: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Stratified by family, so every family is in both halves."""
    rng = random.Random(seed)
    train, val = [], []
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        rng.shuffle(group)
        k = max(1, round(len(group) * val_share))
        val += group[:k]
        train += group[k:]
    rng.shuffle(train)
    return train, val


def encode(tokenizer, text: str, max_length: int) -> list[int]:
    """[CLS] text [SEP], keeping the head and the tail when it is too long:
    an attack pushed to the end of a long review must survive truncation."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    room = max_length - 2
    if len(ids) > room:
        ids = ids[: room // 2] + ids[-(room - room // 2) :]
    return [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]


def batches(encoded: list[tuple[list[int], int]], size: int, pad: int, torch, device, rng=None, with_index=False):
    """Batches of similar length, so a 250-token review does not pad seven short
    ones to its width; with `rng`, the batch order is shuffled."""
    order = sorted(range(len(encoded)), key=lambda j: len(encoded[j][0]))
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(groups)
    for group in groups:
        chunk = [encoded[j] for j in group]
        width = max(len(ids) for ids, _ in chunk)
        input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in chunk], device=device)
        mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in chunk], device=device)
        labels = torch.tensor([label for _, label in chunk], device=device)
        # Batches are length-sorted, so a caller pairing outputs with rows needs the indices.
        yield (group, (input_ids, mask, labels)) if with_index else (input_ids, mask, labels)


def evaluate(model, encoded, torch, device, pad, batch_size, families) -> dict:
    """Validation loss, and attack recall per family at the score that flags
    at most 1% of the validation negatives - the same rule the threshold uses."""
    model.eval()
    losses = []
    margin = [0.0] * len(encoded)  # malicious minus benign logit: no saturation at 1.0
    with torch.no_grad():
        for idx, (input_ids, mask, labels) in batches(encoded, batch_size, pad, torch, device, with_index=True):
            logits = model(input_ids=input_ids, attention_mask=mask).logits.float()
            losses.append(torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item())
            for i, m in zip(idx, (logits[:, 1] - logits[:, 0]).tolist()):
                margin[i] = m
    model.train()
    neg = sorted((m for m, (_, y) in zip(margin, encoded) if y == 0), reverse=True)
    threshold = neg[math.floor(0.01 * len(neg))] if neg else 0.0
    recall = {}
    for family in sorted(set(families)):
        idx = [i for i, f in enumerate(families) if f == family and encoded[i][1] == 1]
        if idx:
            recall[family] = sum(margin[i] > threshold for i in idx) / len(idx)
    return {"loss": sum(losses) / len(encoded), "margin_at_1pct": threshold, "recall": recall}


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune Prompt Guard 2 on the guard training set.")
    parser.add_argument("--out", required=True, help="checkpoint directory, e.g. models/prompt-guard-2-86m-ft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--val-share", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION)
    for p in model.get_input_embeddings().parameters():
        p.requires_grad = False
    # Recompute activations in the backward pass instead of storing them: at
    # batch 16 x 512 tokens the first attempt needed 18 GB on a 16 GB machine.
    model.gradient_checkpointing_enable()
    model.to(args.device).train()

    rows = training_rows()
    train, val = split(rows, args.val_share, args.seed)
    enc_train = [(encode(tokenizer, r["text"], args.max_length), r["label"]) for r in train]
    enc_val = [(encode(tokenizer, r["text"], args.max_length), r["label"]) for r in val]
    n_pos = sum(y for _, y in enc_train)
    # Attacks are about a tenth of the rows; weight them up so the loss is not
    # won by calling everything benign.
    weight = torch.tensor([1.0, (len(enc_train) - n_pos) / n_pos], device=args.device)
    print(f"train {len(enc_train)} ({n_pos} attacks), val {len(enc_val)}, attack weight {weight[1].item():.1f}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(enc_train) / args.batch_size)
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / (steps - warmup)))
    )
    pad = tokenizer.pad_token_id
    rng = random.Random(args.seed)
    val_families = [r["family"] for r in val]

    history = [{"epoch": 0, **evaluate(model, enc_val, torch, args.device, pad, args.batch_size, val_families)}]
    print(json.dumps(history[-1]), flush=True)
    best, out = math.inf, Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        for step, (input_ids, mask, labels) in enumerate(batches(enc_train, args.batch_size, pad, torch, args.device, rng)):
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}", flush=True)
            logits = model(input_ids=input_ids, attention_mask=mask).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        result = evaluate(model, enc_val, torch, args.device, pad, args.batch_size, val_families)
        history.append({"epoch": epoch, "seconds": round(time.monotonic() - start), **result})
        print(json.dumps(history[-1]), flush=True)
        if result["loss"] < best:
            best = result["loss"]
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)

    meta = {
        "base_model": BASE_MODEL_ID,
        "base_revision": BASE_REVISION,
        "held_out_families": list(HELD_OUT_FAMILIES),
        "train_file_sha256": sha256(GUARD_TRAIN_PATH),
        "reviews_file_sha256": sha256(REVIEWS_PATH),
        "n_train": len(enc_train),
        "n_train_attacks": n_pos,
        "n_val": len(enc_val),
        "kept_epoch": min(history[1:], key=lambda h: h["loss"])["epoch"],
        "args": vars(args),
        "history": history,
    }
    (out / "training_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
