"""Tokenize WikiText-103 (raw) with GPT-2 BPE into uint16 memmaps for train_lm.py.

    python lm_data.py            # lm_data/raw/wikitext-103-raw/wiki.{train,valid,test}.raw -> lm_data/{split}.bin

Articles (top-level " = Title = " headings) are separated by the GPT-2 end-of-text token, so documents
can be told apart. The raw files are the standard ones, so perplexities are comparable to published
token-level GPT-2-BPE WikiText-103 numbers (not to word-level perplexity).
"""
import os
import re

import numpy as np
import tiktoken

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "lm_data", "raw", "wikitext-103-raw")
OUT = os.path.join(HERE, "lm_data")
TITLE = re.compile(r"^ = [^=].* = $")


def articles(path):
    doc = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if TITLE.match(line.rstrip("\n")) and doc:
                yield "".join(doc)
                doc = []
            doc.append(line)
    if doc:
        yield "".join(doc)


def main():
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    for split in ("valid", "test", "train"):
        docs = list(articles(os.path.join(RAW, f"wiki.{split}.raw")))
        ids = enc.encode_ordinary_batch(docs, num_threads=8)
        n = sum(len(x) + 1 for x in ids)
        arr = np.memmap(os.path.join(OUT, f"{split}.bin"), dtype=np.uint16, mode="w+", shape=(n,))
        i = 0
        for x in ids:
            arr[i:i + len(x)] = x
            arr[i + len(x)] = eot
            i += len(x) + 1
        arr.flush()
        print(f"{split}: {len(docs):,} articles, {n:,} tokens")


if __name__ == "__main__":
    main()
