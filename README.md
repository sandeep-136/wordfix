# Wordfix

A spelling corrector and next-word predictor trained on public-domain books,
running entirely in the browser: https://sandeep-136.github.io/wordfix/

No server and no API key. The Python side trains a model and evaluates it; the
page downloads the 1.3 MB model and runs the same algorithm in JavaScript.

## What it is

- **Check**: paste a paragraph. Every word outside the model's vocabulary is
  listed with its three best corrections, ranked by `P(word) x P(word | previous
  word)`. Tap a suggestion to apply it. Each suggestion can be opened to show
  the count, the two log-probabilities and the total, so the ranking is not a
  black box.
- **Predict**: type a word and get the most likely next words with their
  probabilities from the bigram counts, falling back to the most common words
  when that word was never seen.
- **Method**: the corpus, the evaluation table, the misses, and the limits.

## How to run it

Open https://sandeep-136.github.io/wordfix/, or serve this folder and open it in a browser. The page uses ES modules, so opening the file directly from disk will not work:

```bash
python3 -m http.server 8000   # http://localhost:8000
```

To retrain the model, see Training and evaluation below.

## Data

Eight Project Gutenberg books, all public domain: *Frankenstein*, *The
Adventures of Sherlock Holmes*, *Moby Dick*, *A Tale of Two Cities*, *Dracula*,
*The Time Machine*, *Alice's Adventures in Wonderland*, *Middlemarch*.
977,674 training words, 108,634 held out. Each book's last 10% of words is held
out, so no held-out sentence was seen in training. Vocabulary: the 14,611 words
that appear at least three times.

## Training and evaluation

```bash
python src/fetch_corpus.py      # download the books into data/raw (about 6 MB)
python src/train.py             # writes assets/model.json and prints the evaluation
python -m pytest tests -q       # 12 tests
```

Evaluation: every 7th held-out word is corrupted with one random
single-character error (deletion, transposition, replacement or insertion), and
the model is asked to correct it with the true previous word as context. 10,314
corruptions, seed 20261214.

| ranker | top-1 | top-3 |
| --- | --- | --- |
| unigram probability alone | 83.58% | 96.54% |
| unigram x bigram context | **85.89%** | **97.03%** |

The context factor is worth 2.31 points at top-1. Both numbers are high because
one-edit corruptions are mostly unambiguous; real typing is messier.

## Limits

- Only out-of-vocabulary words are checked. A real word used in the wrong place
  ("their" for "there") is left alone.
- One edit at a time, plus two edits for words of five letters or fewer.
- The vocabulary is nineteenth-century fiction: modern names and jargon get
  flagged, and a proper noun that never appears in these eight books gets no
  suggestion at all.
- The next-word model is a bigram with unigram backoff. It knows the previous
  word and nothing else.
- The corruption in the evaluation is mechanical, so the numbers measure this
  corrector on that noise, not on real typing.

## Project layout

```
src/model.py        tokeniser, edit distance, the corrector and the predictor
src/train.py        split, build the model, evaluate, write assets/model.json
src/fetch_corpus.py download the public-domain books
assets/model.json   the trained model the page loads
assets/app.js       the same algorithm in JavaScript, plus the three screens
tests/              12 tests over the maths and the evaluation harness
```

A project by Sandeep Sagar
