"""Stream FineWeb-Edu sample-10BT, tokenize with GPT-2 BPE, write uint16 bins.

    python prep_fineweb.py --out-dir lm_data_fineweb --train-tokens 2e9 --valid-tokens 5e6

Documents are separated by the GPT-2 end-of-text token. The first --valid-tokens tokens become
valid.bin and test.bin; the next --train-tokens tokens become train.bin. Parquet shards are deleted
after they are consumed so the working set stays small.
"""
import argparse
import json
import os
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import tiktoken

API = "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/tree/main/sample/10BT"
BASE = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/"


def shard_paths():
    with urllib.request.urlopen(API, timeout=60) as r:
        rows = json.load(r)
    paths = sorted(x["path"] for x in rows if x["path"].endswith(".parquet"))
    if not paths:
        raise RuntimeError("no parquet shards listed for FineWeb-Edu sample/10BT")
    return paths


def download(url, dest):
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="lm_data_fineweb")
    p.add_argument("--train-tokens", type=float, default=2e9)
    p.add_argument("--valid-tokens", type=float, default=5e6)
    p.add_argument("--cache-dir", default="lm_data_fineweb/shards")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.cache_dir, exist_ok=True)

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    need_valid = int(a.valid_tokens)
    need_train = int(a.train_tokens)
    valid, train = [], []
    n_valid = n_train = 0

    for rel in shard_paths():
        if n_valid >= need_valid and n_train >= need_train:
            break
        local = os.path.join(a.cache_dir, os.path.basename(rel))
        if not os.path.exists(local):
            print(f"download {rel}", flush=True)
            download(BASE + rel, local)
        table = pq.read_table(local, columns=["text"])
        texts = table.column("text").to_pylist()
        print(f"tokenize {os.path.basename(rel)} docs {len(texts)}", flush=True)
        for i in range(0, len(texts), 256):
            batch = [t for t in texts[i:i + 256] if t]
            ids = enc.encode_ordinary_batch(batch, num_threads=8)
            for seq in ids:
                piece = np.asarray(seq + [eot], dtype=np.uint16)
                if n_valid < need_valid:
                    valid.append(piece)
                    n_valid += len(piece)
                elif n_train < need_train:
                    train.append(piece)
                    n_train += len(piece)
                else:
                    break
            if n_valid >= need_valid and n_train >= need_train:
                break
        os.remove(local)
        print(f"progress valid {n_valid} train {n_train}", flush=True)

    if n_train < need_train:
        raise RuntimeError(f"only {n_train} training tokens available")

    def write(name, chunks, n):
        arr = np.memmap(os.path.join(a.out_dir, f"{name}.bin"), dtype=np.uint16, mode="w+", shape=(n,))
        i = 0
        for c in chunks:
            take = min(len(c), n - i)
            arr[i:i + take] = c[:take]
            i += take
            if i >= n:
                break
        arr.flush()
        print(f"{name}: {n:,} tokens", flush=True)

    write("valid", valid, need_valid)
    write("test", valid, need_valid)
    write("train", train, need_train)


if __name__ == "__main__":
    main()
