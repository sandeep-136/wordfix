"""Download the public-domain books the model is trained on.

Project Gutenberg plain-text files, chosen for a spread of vocabulary rather
than one author's habits. Every file is public domain in the US.
"""

import os
import urllib.request

BOOKS = [
    ("frankenstein", 84, "Frankenstein; or, The Modern Prometheus", "Mary Shelley"),
    ("sherlock", 1661, "The Adventures of Sherlock Holmes", "Arthur Conan Doyle"),
    ("moby-dick", 2701, "Moby Dick; or, The Whale", "Herman Melville"),
    ("two-cities", 98, "A Tale of Two Cities", "Charles Dickens"),
    ("dracula", 345, "Dracula", "Bram Stoker"),
    ("time-machine", 35, "The Time Machine", "H. G. Wells"),
    ("alice", 11, "Alice's Adventures in Wonderland", "Lewis Carroll"),
    ("middlemarch", 145, "Middlemarch", "George Eliot"),
]

URL = "https://www.gutenberg.org/cache/epub/%d/pg%d.txt"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for slug, gid, title, author in BOOKS:
        path = os.path.join(OUT, slug + ".txt")
        if os.path.exists(path) and os.path.getsize(path) > 10000:
            print("have", slug)
            continue
        url = URL % (gid, gid)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                body = r.read().decode("utf-8", "replace")
        except Exception as exc:
            print("failed", slug, exc)
            continue
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
        print("saved", slug, len(body))


if __name__ == "__main__":
    main()
