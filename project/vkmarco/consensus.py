import hashlib
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .lexical import FEATURES, STOP, stem, tokens


def candidate_terms(text, excluded, limit):
    return {stem(t) for t in tokens(text)[:limit] if t not in STOP and len(t) > 1} - excluded


def group_consensus(texts, query, priors):
    excluded = {stem(t) for t in tokens(query)}
    results = []
    for field, limit in enumerate((30, 75)):
        docs = [candidate_terms(text[field], excluded, limit) for text in texts]
        df = Counter(term for doc in docs for term in doc)
        confidence = Counter()
        for prior, doc in zip(priors, docs):
            for term in doc:
                confidence[term] += prior
        for row, doc in enumerate(docs):
            weight = np.asarray([math.log1p(df[term] - 1) for term in doc])
            other = np.asarray([max(0, confidence[term] - priors[row]) for term in doc])
            coverage = np.count_nonzero(weight) / max(1, len(doc))
            agreement = np.dot(weight, other) / max(1.0, weight.sum())
            peak = np.max(other, initial=0)
            if field == 0:
                results.append([coverage, agreement, peak])
            else:
                results[row].extend([coverage, agreement, peak])
    return results


def extension(groups, pairs, queries, passages, passage_path, x, cache):
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    path = cache / f"consensus-{passage_path.stem}-{digest}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    texts = [(title, passage or head) for title, head, passage in passages]
    result = np.empty((len(x), 6), dtype=np.float32)
    for count, group in enumerate(groups, 1):
        bm25 = x[group, FEATURES.index("bm25f")]
        scaled = (bm25 - bm25.max()) / max(.05, bm25.std())
        priors = np.exp(scaled)
        priors /= priors.sum()
        result[group] = group_consensus([texts[i] for i in group], queries[pairs[group[0]][0]], priors)
        if count % 3000 == 0:
            print(f"Consensus: {count:,}/{len(groups):,} queries", flush=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, result)
    os.replace(tmp, path)
    return result
