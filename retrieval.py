"""Lexical retrieval, rank fusion, evaluation and the query-aware policy."""
import csv
import io
import re
import zipfile
from collections import Counter, defaultdict

import numpy as np

GRID = np.linspace(0, 1, 11)
DISCOUNT = 1 / np.log2(np.arange(2, 12))
GROUPS = {"length": [0], "idf": [1], "surface": [2, 3],
          "overlap": [4], "gaps": [5, 6]}


def tokenize(text):
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        self.size = len(documents)
        postings = defaultdict(list)
        lengths = np.zeros(self.size)
        for i, text in enumerate(documents):
            tokens = tokenize(text.lower())
            lengths[i] = len(tokens)
            for token, count in Counter(tokens).items():
                postings[token].append((i, count))
        self.idf = {}
        self.index = {}
        normalizer = k1 * (1 - b + b * lengths / lengths.mean())
        for token, pairs in postings.items():
            ids, tf = np.array(pairs).T
            self.idf[token] = np.log((self.size + 1) / (len(ids) + 0.5))
            weights = self.idf[token] * (k1 + 1) * tf / (tf + normalizer[ids])
            self.index[token] = (ids, weights)

    def score(self, text):
        scores = np.zeros(self.size)
        for term in tokenize(text.lower()):
            if term in self.index:
                ids, weights = self.index[term]
                scores[ids] += weights
        return scores


def scale(x):
    return (x - x.min()) / max(float(np.ptp(x)), 1e-12)


def order(scores):
    return np.argsort(-scores, kind="stable")


def features(text, index, lexical, neural):
    tokens = tokenize(text)
    n = max(len(tokens), 1)
    rare = sum(index.idf.get(t.lower(), 0) for t in tokens) / n
    digit = sum(any(c.isdigit() for c in t) for t in tokens) / n
    upper = sum(t.isupper() and len(t) > 1 for t in tokens) / n
    first, second = order(lexical)[:10], order(neural)[:10]
    overlap = len(set(first) & set(second)) / 10
    return [np.log1p(len(tokens)), rare, digit, upper, overlap,
            lexical[first[0]] - lexical[first[9]], neural[second[0]] - neural[second[9]]]


def rrf(lexical, neural):
    scores = np.zeros(len(lexical))
    reciprocal = 1 / (60 + np.arange(1, len(lexical) + 1))
    for channel in (lexical, neural):
        scores[order(channel)] += reciprocal
    return scores


def evaluate(top, relevance):
    """Linear-gain nDCG, binary recall and reciprocal rank, all at ten."""
    ideal = sorted(relevance.values(), reverse=True)[:10]
    if not ideal or min(relevance.values()) <= 0:
        raise ValueError("Expected positive relevance grades")
    grades = np.array([relevance.get(int(i), 0) for i in top[:10]])
    hits = np.flatnonzero(grades)
    ndcg = grades @ DISCOUNT[:len(grades)] / (ideal @ DISCOUNT[:len(ideal)])
    return ndcg, len(hits) / len(relevance), 1 / (1 + hits[0]) if len(hits) else 0


def qrels(cache, name, did, split):
    mapping = {d: i for i, d in enumerate(did)}
    rel = defaultdict(dict)
    with zipfile.ZipFile(cache / (name + ".zip")) as archive:
        raw = archive.read(f"{name}/qrels/{split}.tsv").decode("utf-8")
    for q, d, score in list(csv.reader(io.StringIO(raw), delimiter="\t"))[1:]:
        if int(score) > 0:
            rel[q][mapping[d]] = int(score)
    return dict(rel)


class Policy:
    """Estimate expected utility at each grid point using multi-output ridge."""
    def __init__(self, x, ndcg, exclude=None):
        self.cols = [i for k, cols in GROUPS.items() if k != exclude for i in cols]
        x = x[:, self.cols]
        self.mean = x.mean(0)
        self.sd = np.maximum(x.std(0), 1e-8)
        z = (x - self.mean) / self.sd
        y = ndcg - ndcg.mean(axis=1, keepdims=True)
        self.offset = y.mean(0)
        penalty = 0.1 * len(z) * np.eye(z.shape[1])
        self.coef = np.linalg.solve(z.T @ z + penalty, z.T @ (y - self.offset))

    def select(self, x):
        z = (np.asarray(x)[:, self.cols] - self.mean) / self.sd
        return np.round(self.offset + z @ self.coef, 12).argmax(axis=1)


def checks():
    assert list(order(np.array([0., 1., 1.]))) == [1, 2, 0]
    assert np.all(scale(np.ones(7)) == 0)
    assert evaluate([2, 1], {2: 2, 1: 1}) == (1., 1., 1.)
    assert np.allclose(evaluate([0, 2], {2: 1}), [1/np.log2(3), 1, 0.5])
    assert evaluate(range(10), {11: 1}) == (0., 0., 0)
    x = np.zeros((4, 7))
    assert (Policy(x, np.eye(4, 11, k=2)).select(x) == 2).all()
    index = BM25(["one two", "two two"])
    assert index.score("one")[0] > index.score("one")[1]


if __name__ == "__main__":
    checks()
    print("Checks passed.")
