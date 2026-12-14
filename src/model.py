"""The correction and prediction model, in plain Python.

The browser runs the same algorithm in JavaScript; keeping this file small and
free of numpy is what makes the two versions comparable line by line.
"""

import math
import re

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
SENTENCE_END = re.compile(r"[.!?]\s")

ALPHABET = "abcdefghijklmnopqrstuvwxyz'"


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.lower())


def edits1(word: str) -> set[str]:
    """Every string one deletion, transposition, replacement or insertion away."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in ALPHABET]
    inserts = [a + c + b for a, b in splits for c in ALPHABET]
    return set(deletes + transposes + replaces + inserts)


class Model:
    def __init__(self, unigram: dict[str, int], bigram: dict[str, dict[str, int]]):
        self.unigram = unigram
        self.bigram = bigram
        self.total = sum(unigram.values())
        self.vocab = set(unigram)

    # ---------- prediction ----------
    def predict(self, previous: str | None, k: int = 5) -> list[tuple[str, float]]:
        """Most likely next words after `previous`, backing off to the unigrams."""
        if previous and previous in self.bigram:
            row = self.bigram[previous]
            total = sum(row.values())
            return sorted(((w, c / total) for w, c in row.items()),
                          key=lambda kv: (-kv[1], kv[0]))[:k]
        return sorted(((w, c / self.total) for w, c in self.unigram.items()),
                      key=lambda kv: (-kv[1], kv[0]))[:k]

    def context_logprob(self, previous: str | None, word: str) -> float:
        """P(word | previous) with add-0.1 smoothing, backing off to the unigram."""
        if previous and previous in self.bigram:
            row = self.bigram[previous]
            numerator = row.get(word, 0) + 0.1
            denominator = sum(row.values()) + 0.1 * len(self.unigram)
            return math.log(numerator / denominator)
        return math.log((self.unigram.get(word, 0) + 0.5) / (self.total + 0.5 * len(self.unigram)))

    # ---------- correction ----------
    def candidates(self, word: str) -> list[str]:
        """Distance-1 neighbours that are in the vocabulary, plus two-step for short words."""
        found = {c for c in edits1(word) if c in self.vocab}
        if not found and len(word) <= 5:
            for first in edits1(word):
                for second in edits1(first):
                    if second in self.vocab:
                        found.add(second)
        return sorted(found)

    def correct(self, word: str, previous: str | None = None, k: int = 3,
                use_context: bool = True) -> list[tuple[str, float]]:
        """Ranked suggestions for a word that is not in the vocabulary.

        Score = P(word) x P(word | previous). With use_context=False only the
        first factor is used, which is the baseline the evaluation compares to.
        """
        if word in self.vocab:
            return []
        scored = []
        for cand in self.candidates(word):
            p_word = (self.unigram[cand] + 0.5) / (self.total + 0.5 * len(self.unigram))
            score = math.log(p_word)
            if use_context:
                score += self.context_logprob(previous, cand)
            scored.append((cand, score))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:k]


def build(tokens: list[str], min_count: int = 3, vocab_size: int = 20000,
          next_words: int = 8) -> Model:
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    kept = sorted(((w, c) for w, c in counts.items() if c >= min_count),
                  key=lambda kv: (-kv[1], kv[0]))[:vocab_size]
    unigram = dict(kept)
    bigrams: dict[str, dict[str, int]] = {}
    for a, b in zip(tokens, tokens[1:]):
        if a in unigram and b in unigram:
            row = bigrams.setdefault(a, {})
            row[b] = row.get(b, 0) + 1
    pruned = {}
    for a, row in bigrams.items():
        top = sorted(row.items(), key=lambda kv: (-kv[1], kv[0]))[:next_words]
        pruned[a] = dict(top)
    return Model(unigram, pruned)


def corrupt(word: str, rng) -> str | None:
    """One random single-character error: deletion, transposition, replacement or insertion."""
    if len(word) < 3:
        return None
    kind = rng.choice(["delete", "transpose", "replace", "insert"])
    i = rng.randrange(len(word))
    if kind == "delete":
        return word[:i] + word[i + 1:]
    if kind == "transpose" and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "replace":
        options = [c for c in ALPHABET if c != word[i]]
        return word[:i] + rng.choice(options) + word[i + 1:]
    return word[:i] + rng.choice(ALPHABET) + word[i:]
