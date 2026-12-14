"""Train the model, evaluate it on corrupted held-out text, write model.json.

Split: each book's first 90% of words train the model, its last 10% are held
out. A held-out word is corrupted with one random single-character error and
the model is asked to correct it, using the true previous word as context.
Two rankers are compared: unigram probability alone, and unigram times the
bigram context probability.
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import build, corrupt, tokenize  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(HERE, "data", "raw")
OUT = os.path.join(HERE, "assets", "model.json")
SAMPLE_EVERY = 7          # evaluate every 7th held-out word
SEED = 20261214


def strip_gutenberg(text: str) -> str:
    start = text.find("*** START")
    end = text.find("*** END")
    if start != -1:
        text = text[text.find("\n", start) + 1:]
    if end != -1:
        text = text[:text.find("*** END")]
    return text


def load_books() -> dict[str, list[str]]:
    books = {}
    for name in sorted(os.listdir(RAW)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(RAW, name), encoding="utf-8") as fh:
            books[name[:-4]] = tokenize(strip_gutenberg(fh.read()))
    return books


def evaluate(model, heldout: list[str]) -> dict:
    rng = random.Random(SEED)
    checked = top1 = top3 = 0
    base_top1 = base_top3 = 0
    examples = []
    for i in range(1, len(heldout) - 1, SAMPLE_EVERY):
        true = heldout[i]
        if true not in model.vocab or len(true) < 3:
            continue
        broken = corrupt(true, rng)
        if not broken or broken in model.vocab or broken == true:
            continue
        checked += 1
        previous = heldout[i - 1]
        with_ctx = [w for w, _ in model.correct(broken, previous, k=3, use_context=True)]
        no_ctx = [w for w, _ in model.correct(broken, previous, k=3, use_context=False)]
        top1 += with_ctx[:1] == [true]
        top3 += true in with_ctx
        base_top1 += no_ctx[:1] == [true]
        base_top3 += true in no_ctx
        if len(examples) < 12 and with_ctx[:1] != [true]:
            examples.append({"typed": broken, "expected": true, "suggested": with_ctx[:3]})
    def pct(n):
        return round(100.0 * n / checked, 2) if checked else 0.0
    return {"checked": checked,
            "context_top1": pct(top1), "context_top3": pct(top3),
            "unigram_top1": pct(base_top1), "unigram_top3": pct(base_top3),
            "misses": examples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--vocab", type=int, default=20000)
    args = ap.parse_args()

    books = load_books()
    train_tokens, heldout = [], []
    for name, tokens in books.items():
        cut = int(len(tokens) * 0.9)
        train_tokens += tokens[:cut]
        heldout += tokens[cut:]
    started = time.time()
    model = build(train_tokens, min_count=args.min_count, vocab_size=args.vocab)
    ev = evaluate(model, heldout)

    payload = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "books": sorted(books),
            "train_tokens": len(train_tokens),
            "heldout_tokens": len(heldout),
            "vocabulary": len(model.vocab),
            "min_count": args.min_count,
            "next_words_per_word": 8,
            "seed": SEED,
            "train_seconds": round(time.time() - started, 1),
            "eval": ev,
        },
        "unigram": model.unigram,
        "bigram": {w: [[k, c] for k, c in row.items()] for w, row in model.bigram.items()},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({"vocab": len(model.vocab), "train": len(train_tokens),
                      "heldout": len(heldout), "eval": {k: v for k, v in ev.items() if k != "misses"},
                      "bytes": os.path.getsize(OUT), "seconds": payload["meta"]["train_seconds"]},
                     indent=1))


if __name__ == "__main__":
    main()
