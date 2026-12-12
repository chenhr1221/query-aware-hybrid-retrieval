"""Download checksum-verified BEIR archives and encode documents and queries."""
import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np
import requests
import torch
from transformers import AutoModel, AutoTokenizer

CHECKSUM = {"scifact": "5f7d1de60b170fc8027bb7898e2efca1",
            "nfcorpus": "a89dba18a62ef92f7d323ec890a0d38d"}
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def dataset(name, directory):
    path = directory / (name + ".zip")
    if not path.exists():
        url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/" + path.name
        reply = requests.get(url, timeout=120)
        reply.raise_for_status()
        data = reply.content
    else:
        data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != CHECKSUM[name]:
        raise ValueError(f"Archive checksum mismatch for {name}")
    if not path.exists():
        path.write_bytes(data)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        def records(filename):
            rows = [json.loads(line) for line in archive.read(name + "/" + filename).splitlines()]
            return {r["_id"]: (r.get("title", "") + " " + r["text"]).strip()
                    for r in sorted(rows, key=lambda row: row["_id"])}
        return records("corpus.jsonl"), records("queries.jsonl")


class Encoder:
    def __init__(self, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval().to(device)

    @torch.inference_mode()
    def encode(self, texts, batch_size=32):
        vectors = []
        for i in range(0, len(texts), batch_size):
            fields = self.tokenizer(texts[i:i+batch_size], padding=True, truncation=True,
                                    max_length=256, return_tensors="pt").to(self.device)
            hidden = self.model(**fields).last_hidden_state
            mask = fields.attention_mask.unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(mean, dim=1).cpu().numpy())
        return np.concatenate(vectors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    encoder = Encoder(args.device)
    print("Device:", args.device, flush=True)
    for name in CHECKSUM:
        documents, queries = dataset(name, args.cache)
        start = time.perf_counter()
        doc_vec = encoder.encode(list(documents.values()))
        query_vec = encoder.encode(list(queries.values()))
        assert doc_vec.shape == (len(documents), 384)
        for matrix in (doc_vec, query_vec):
            assert np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)
        np.savez(args.cache / (name + ".npz"), documents=doc_vec, queries=query_vec,
                 did=list(documents), qid=list(queries), revision=REVISION)
        print(name, doc_vec.shape, query_vec.shape, round(time.perf_counter()-start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
