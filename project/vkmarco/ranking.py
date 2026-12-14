import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from .lexical import FEATURES, describe_document, describe_query, parse_document, query_relative, score_pair, stem, tokens

FILES = (
    "vkmarco-doctrain-queries.tsv", "vkmarco-doctrain-qrels.tsv",
    "vkmarco-doceval-queries.tsv", "objects.csv", "vkmarco-docs.tsv",
)
SEED = 20261205


def read_queries(path):
    with path.open(encoding="utf-8-sig") as file:
        return dict(line.rstrip("\r\n").split("\t", 1) for line in file)


def load_data(data):
    train, qrels, test, candidates, _ = (data / name for name in FILES)
    queries = read_queries(train)
    test_queries = read_queries(test)
    if queries.keys() & test_queries.keys():
        raise ValueError("Train and test QueryId overlap")
    queries.update(test_queries)
    pairs, labels, objects = [], [], []
    seen = set()
    with qrels.open(encoding="utf-8-sig") as file:
        for line in file:
            q, _, d, grade = line.split()
            if (q, d) in seen or q in test_queries or int(grade) not in range(4):
                raise ValueError(f"Invalid training pair: {line.strip()}")
            seen.add((q, d))
            pairs.append((q, d))
            labels.append(int(grade))
    train_rows = len(pairs)
    with candidates.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            q, d = row["QueryId"], row["DocumentId"]
            if q not in test_queries:
                raise ValueError(f"Unknown test query {q}")
            pairs.append((q, d))
            objects.append(row["ObjectId"])
            labels.append(-1)
    if not train_rows or not objects or len(objects) != len(set(objects)):
        raise ValueError("Missing pairs or duplicate ObjectId")
    return queries, pairs, np.asarray(labels, dtype=np.int8), objects


def corpus_stats(path, vocabulary):
    totals = np.zeros(4, dtype=np.int64)
    freq = Counter()
    count = 0
    with path.open("rb") as file:
        for index, line in enumerate(file):
            if index % 19:
                continue
            _, url, title, body = parse_document(line)
            fields = [tokens(title)[:100], tokens(body)[:2200], tokens(url)]
            totals += [len(field) for field in fields] + [min(120, len(fields[1]))]
            words = {stem(word) for word in set(fields[0]).union(fields[1])}
            freq.update(words & vocabulary)
            count += 1
    if not count:
        raise ValueError("Empty document file")
    idf = {term: math.log1p((count - freq[term] + .5) / (freq[term] + .5)) for term in vocabulary}
    print(f"IDF from {count:,} sampled documents", flush=True)
    return idf, np.maximum(totals / count, 1)


def init_worker(queries, idf, averages):
    global worker_queries, worker_idf, worker_averages
    worker_queries, worker_idf, worker_averages = queries, idf, averages


def extract_batch(batch):
    result = []
    for line, rows in batch:
        _, url, title, body = parse_document(line)
        doc = describe_document(url, title, body)
        host, matches = doc[-2:]
        for row, q in rows:
            values, start = score_pair(worker_queries[q], doc, worker_idf, worker_averages)
            selected = matches[start:start + 124]
            passage = body[selected[0].start():selected[-1].end()] if selected else ""
            result.append((row, values, host, title[:400], body[:650], passage[:1000]))
    return result


def cache_key(data):
    sources = [Path(__file__), Path(__file__).with_name("lexical.py")]
    inputs = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in (data / f for f in FILES)]
    content = b"".join(p.read_bytes() for p in sources) + repr(inputs).encode()
    return hashlib.sha256(content).hexdigest()[:16]


def features_for(data, queries, pairs, groups, cache, workers):
    cache.mkdir(parents=True, exist_ok=True)
    key = cache_key(data)
    packed = cache / f"lexical-{key}.npz"
    texts = cache / f"passages-{key}.jsonl"
    if packed.is_file() and texts.is_file():
        with np.load(packed, allow_pickle=False) as archive:
            return archive["features"], texts
    described = {q: describe_query(text) for q, text in queries.items()}
    path = data / FILES[-1]
    vocabulary = {term for query in described.values() for term in query[2]}
    idf, averages = corpus_stats(path, vocabulary)
    rows_by_doc = defaultdict(list)
    for row, (q, d) in enumerate(pairs):
        rows_by_doc[d.encode()].append((row, q))
    raw = np.empty((len(pairs), len(FEATURES)), dtype=np.float32)
    hosts = np.empty(len(pairs), dtype=object)
    done_count = 0
    pending = set()
    print(f"Extracting {len(pairs):,} pairs from {len(rows_by_doc):,} documents", flush=True)
    temp_texts = texts.with_suffix(".tmp")
    with (
        ProcessPoolExecutor(workers, initializer=init_worker, initargs=(described, idf, averages)) as pool,
        path.open("rb") as file,
        temp_texts.open("w", encoding="utf-8") as out,
    ):
        def collect(completed):
            nonlocal done_count
            for future in completed:
                for row, values, host, title, head, passage in future.result():
                    raw[row] = values
                    hosts[row] = host
                    out.write(json.dumps([row, title, head, passage], ensure_ascii=False) + "\n")
                    done_count += 1
                if done_count // 25000 != collect.reported:
                    collect.reported = done_count // 25000
                    print(f"  {done_count:,}/{len(pairs):,} pairs", flush=True)

        collect.reported = 0
        batch = []
        for line in file:
            doc_id = line.partition(b"\t")[0].removeprefix(b"\xef\xbb\xbf")
            rows = rows_by_doc.pop(doc_id, None)
            if rows is None:
                continue
            batch.append((line[:64_000], rows))
            if len(batch) == 384:
                pending.add(pool.submit(extract_batch, batch))
                batch = []
                if len(pending) >= 2 * workers:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    collect(completed)
        if batch:
            pending.add(pool.submit(extract_batch, batch))
        collect(pending)
    if rows_by_doc or done_count != len(pairs):
        raise ValueError(f"Missing candidate documents: {len(rows_by_doc)}; processed {done_count} pairs")
    features = query_relative(raw, groups, hosts)
    np.savez(packed.with_suffix(".tmp.npz"), features=features)
    os.replace(temp_texts, texts)
    os.replace(packed.with_suffix(".tmp.npz"), packed)
    return features, texts


def make_groups(pairs):
    indices = defaultdict(list)
    for i, (q, _) in enumerate(pairs):
        indices[q].append(i)
    return [np.asarray(rows, dtype=np.int32) for rows in indices.values()]


def split_groups(groups, labels):
    train = [group for group in groups if labels[group[0]] >= 0]
    test = [group for group in groups if labels[group[0]] < 0]
    order = np.random.default_rng(SEED).permutation(len(train))
    holdout = max(1, round(len(train) * .15))
    tune = max(1, round(len(train) * .15))
    if len(train) <= holdout + tune:
        raise ValueError("At least three labeled query groups are needed")
    return (
        [train[i] for i in order[holdout + tune:]],
        [train[i] for i in order[holdout:holdout + tune]],
        [train[i] for i in order[:holdout]], test,
    )


DISCOUNTS = np.log2(np.arange(2, 12))


def ndcg_queries(labels, scores, groups):
    result = []
    for rows in groups:
        truth = 2.0 ** labels[rows] - 1
        ideal = np.sort(truth)[::-1][:10]
        denom = sum(ideal / DISCOUNTS[:len(ideal)])
        order = np.argsort(-scores[rows], kind="stable")[:10]
        result.append(sum(truth[order] / DISCOUNTS[:len(order)]) / denom if denom else 0.0)
    return np.array(result)


def normalize(values, groups):
    result = np.zeros(len(values), dtype=np.float32)
    for rows in groups:
        scores = values[rows]
        result[rows] = (scores - scores.mean()) / max(scores.std(), 1e-8)
    return result


def arrays(groups):
    return np.concatenate(groups), [len(group) for group in groups]


def write_submission(path, objects, values, sample):
    if len(values) != len(objects) or not np.isfinite(values).all():
        raise ValueError("Invalid prediction count or non-finite score")
    if sample.exists():
        with sample.open(encoding="utf-8-sig", newline="") as file:
            sample_ids = [row["ObjectId"] for row in csv.DictReader(file)]
        if len(sample_ids) != len(objects) or set(sample_ids) != set(objects):
            raise ValueError("ObjectId values differ from sample_submission.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ObjectId", "Score"])
        writer.writerows((obj, f"{value:.10g}") for obj, value in zip(objects, values))
    os.replace(temp, path)


def load_passages(path, n):
    text = [None] * n
    with path.open(encoding="utf-8") as file:
        for line in file:
            i, *fields = json.loads(line)
            text[i] = fields
    if any(fields is None for fields in text):
        raise ValueError("Incomplete passage cache")
    return text
