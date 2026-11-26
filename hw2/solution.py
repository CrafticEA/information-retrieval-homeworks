#!/usr/bin/env python3
"""Classical fielded text ranking. No learned ranker or external relevance data."""

import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import Stemmer
import pymorphy3

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
STEMMER = Stemmer.Stemmer("russian")
ENGLISH_STEMMER = Stemmer.Stemmer("english")
MORPH = pymorphy3.MorphAnalyzer()
MODES = ["raw", "stem", "lemma", "content", "char"]
VERSION = 4
STOP_WORDS = frozenset(
    """
и в во на по с со для от за к ко о об а но или у из до при без над под между
это этот эта эти то тот та те как какой какая какие какое что кто где когда
который которая которые которое ли же бы быт быть был была были есть не ни
он она они оно его ее их мы вы я ты наш ваш свой мой твой еще уже только
the a an and or of to in on for from with by at as is are was were be been
this that these those it its i you he she they we my your our their how what
which who when where can do does did not no will would should
""".split()
)
LOOKALIKES = str.maketrans("авсенкмор тху".replace(" ", ""), "abcehkmoptxy")
UNITS = {
    "г": "g",
    "гр": "g",
    "g": "g",
    "gr": "g",
    "грамм": "g",
    "кг": "kg",
    "kg": "kg",
    "мг": "mg",
    "mg": "mg",
    "мл": "ml",
    "ml": "ml",
    "мм": "mm",
    "mm": "mm",
    "см": "cm",
    "cm": "cm",
    "гб": "gb",
    "gb": "gb",
    "тб": "tb",
    "tb": "tb",
    "мгц": "mhz",
    "mhz": "mhz",
    "ггц": "ghz",
    "ghz": "ghz",
}


def canonical_tokens(tokens):
    """Normalize units and visually identical letters in alphanumeric model codes."""
    result, i = [], 0
    while i < len(tokens):
        word = tokens[i]
        if word.isdecimal() and i + 1 < len(tokens) and tokens[i + 1] in UNITS:
            result.extend([word + UNITS[tokens[i + 1]], word])
            i += 2
            continue
        match = re.fullmatch(r"(\d+)([^\W\d_]+)", word)
        if match and match[2] in UNITS:
            result.extend([match[1] + UNITS[match[2]], match[1]])
        else:
            result.append(word.translate(LOOKALIKES) if any(c.isdigit() for c in word) else word)
        i += 1
    return result


def deduplicate_tokens(tokens, width=8):
    """Remove repeated eight-token blocks while retaining the first occurrence."""
    if len(tokens) < width * 2:
        return tokens
    seen, difference = set(), [0] * (len(tokens) + 1)
    for i in range(len(tokens) - width + 1):
        gram = tuple(tokens[i : i + width])
        if gram in seen:
            difference[i] += 1
            difference[i + width] -= 1
        else:
            seen.add(gram)
    result, depth = [], 0
    for token, delta in zip(tokens, difference):
        depth += delta
        if not depth:
            result.append(token)
    return result


@lru_cache(maxsize=500_000)
def lemma(word):
    if word.isascii():
        return ENGLISH_STEMMER.stemWord(word)
    if MORPH.word_is_known(word):
        return MORPH.parse(word)[0].normal_form
    return STEMMER.stemWord(word)


@lru_cache(maxsize=1)
def content_stop_stems():
    return frozenset(STEMMER.stemWords([lemma(t) for t in STOP_WORDS]))


def tokenize(text):
    return TOKEN.findall(text.lower().replace("ё", "е"))


def normalize(tokens, mode):
    if mode == "raw":
        return tokens
    if mode == "lemma":
        return [lemma(t) for t in tokens]
    if mode == "content":
        normalized = STEMMER.stemWords([lemma(t) for t in canonical_tokens(tokens)])
        return [t for t in normalized if t not in content_stop_stems()]
    if mode == "char":
        grams = []
        for word in canonical_tokens(tokens):
            if word in STOP_WORDS:
                continue
            if len(word) <= 3:
                grams.append("=" + word)
            bounded = "^" + word + "$"
            grams.extend(
                bounded[i : i + width] for width in [3, 4] for i in range(len(bounded) - width + 1)
            )
        return grams
    result = STEMMER.stemWords(tokens)
    english_indices = [i for i, t in enumerate(tokens) if t.isascii() and t.isalpha()]
    english = ENGLISH_STEMMER.stemWords([tokens[i] for i in english_indices])
    for i, t in zip(english_indices, english):
        result[i] = t
    return result


def document_fields(raw_fields, mode):
    source = raw_fields
    if mode == "char":
        source = [raw_fields[0][:60], raw_fields[1][:120], raw_fields[2], raw_fields[1][:40]]
    fields = [normalize(ts, mode) for ts in source]
    if mode == "content":
        fields[0] = fields[0][:60]
        fields[1] = deduplicate_tokens(fields[1])
        fields[3] = fields[1][:60]
    return fields


def read_queries(path):
    with open(path, encoding="utf-8-sig") as f:
        return {int(q): t for q, t in (line.rstrip("\r\n").split("\t", 1) for line in f)}


def read_qrels(path):
    result = defaultdict(dict)
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            q, _, d, label = line.split()
            result[int(q)][d] = int(label)
    return dict(result)


def iter_docs(path):
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            fields = line.rstrip("\r\n").split("\t", 3)
            fields += [""] * (4 - len(fields))
            yield fields


def load_pairs(data_dir):
    train_path = data_dir / "vkmarco-doctrain-qrels.tsv"
    queries = read_queries(data_dir / "vkmarco-doceval-queries.tsv")
    pairs, labels, object_ids = [], [], []
    if train_path.exists():
        tq = read_queries(data_dir / "vkmarco-doctrain-queries.tsv")
        if set(tq) & set(queries):
            raise ValueError("Train/test QueryId overlap")
        queries.update(tq)
        for q, rels in sorted(read_qrels(train_path).items()):
            for d, label in sorted(rels.items()):
                pairs.append((q, d))
                labels.append(label)
                object_ids.append(-1)
    with open(data_dir / "objects.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pairs.append((int(row["QueryId"]), row["DocumentId"]))
            labels.append(-1)
            object_ids.append(int(row["ObjectId"]))
    if len(set(x for x in object_ids if x >= 0)) != sum(x >= 0 for x in object_ids):
        raise ValueError("Duplicate ObjectId")
    return queries, pairs, np.array(labels), np.array(object_ids)


def fingerprint(data_dir, version=VERSION):
    names = sorted(p for p in data_dir.iterdir() if p.suffix in {".tsv", ".csv"})
    info = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in names]
    return hashlib.sha256(json.dumps([version, info]).encode()).hexdigest()[:20]


def proximity(tokens, query):
    """Ordered adjacent query bigrams and narrowest complete unordered window."""
    if len(query) < 2:
        return 0.0, 0.0
    bigrams = set(zip(query, query[1:]))
    phrase = sum((a, b) in bigrams for a, b in zip(tokens, tokens[1:])) / len(bigrams)
    wanted = set(query)
    events = [(i, t) for i, t in enumerate(tokens) if t in wanted]
    seen, left, best = Counter(), 0, math.inf
    for pos, term in events:
        seen[term] += 1
        while len(seen) == len(wanted):
            start, old = events[left]
            best = min(best, pos - start + 1)
            seen[old] -= 1
            if not seen[old]:
                del seen[old]
            left += 1
    return math.log1p(phrase), (len(wanted) / best if best < math.inf else 0.0)


def best_passages(tokens, query, idfs, columns=None, return_focus=False):
    """Maximum BM25-like evidence in windows of 30, 100 and 300 tokens.

    Windows start at a matching token. A sliding window evaluates all such
    positions, with frequencies saturated BEFORE summing query term evidence.
    """
    wanted = dict(zip(query, idfs))
    events = [(i, t) for i, t in enumerate(tokens) if t in wanted]
    result, focused = [], []
    total_idf = max(sum(wanted.values()), 1e-10)
    for column, width in enumerate([30, 100, 300]):
        if columns is not None and column not in columns:
            result.append(0.0)
            focused.append(0.0)
            continue
        counts, right, current, best, covered, best_focus = Counter(), 0, 0.0, 0.0, 0.0, 0.0
        for left, (start, term) in enumerate(events):
            while right < len(events) and events[right][0] < start + width:
                t = events[right][1]
                count = counts[t]
                current += wanted[t] * ((count + 1) / (count + 2) - count / (count + 1))
                if count == 0:
                    covered += wanted[t]
                counts[t] += 1
                right += 1
            best = max(best, current)
            best_focus = max(best_focus, current * covered / total_idf)
            count = counts[term]
            current -= wanted[term] * (count / (count + 1) - (count - 1) / count)
            counts[term] -= 1
            if count == 1:
                covered -= wanted[term]
        result.append(best)
        focused.append(best_focus)
    return result + focused if return_focus else result


def build_features(data_dir, cache_dir=None, requested_specs=None):
    start = time.perf_counter()
    key = fingerprint(data_dir)
    cache = cache_dir / f"features-{key}.npz" if cache_dir else None
    if cache and cache.exists():
        print(f"Loading {cache}", flush=True)
        with np.load(cache, allow_pickle=False) as z:
            return dict(z)
    if requested_specs is not None:
        signature = hashlib.sha256(
            json.dumps(requested_specs, sort_keys=True).encode()
        ).hexdigest()[:12]
        cache = cache_dir / f"features-{key}-{signature}.npz" if cache_dir else None
        if cache and cache.exists():
            print(f"Loading {cache}", flush=True)
            with np.load(cache, allow_pickle=False) as z:
                return dict(z)
    queries, pairs, labels, objects = load_pairs(data_dir)
    qids = np.array([q for q, _ in pairs])
    rows_by_doc = defaultdict(list)
    for i, (q, d) in enumerate(pairs):
        rows_by_doc[d].append((i, q))
    modes = (
        MODES
        if requested_specs is None
        else sorted({s.get("mode", "stem") for s in requested_specs})
    )
    kinds = {
        m: (
            ({"cosine"} if m == "char" else {"cosine", "prox", "passage"})
            if requested_specs is None
            else {s["kind"] for s in requested_specs if s.get("mode", "stem") == m}
        )
        for m in modes
    }
    columns = {
        m: (
            set(range(3))
            if requested_specs is None
            else {
                s["column"]
                for s in requested_specs
                if s["kind"] in {"passage", "focus"} and s.get("mode", "stem") == m
            }
        )
        for m in modes
    }
    prox_columns = {
        m: (
            set(range(4))
            if requested_specs is None
            else {
                s["column"]
                for s in requested_specs
                if s["kind"] == "prox" and s.get("mode", "stem") == m
            }
        )
        for m in modes
    }
    df = {mode: Counter() for mode in modes}
    cf = {mode: Counter() for mode in modes}
    qtokens = {
        mode: {q: normalize(tokenize(t), mode) for q, t in queries.items()} for mode in modes
    }
    vocabulary = {m: set(t for ts in qtokens[m].values() for t in ts) for m in modes}
    total_len = np.zeros(4, dtype=np.float64)
    special_totals = {m: np.zeros(4, dtype=np.float64) for m in modes if m in {"content", "char"}}
    n = 0
    print("Pass 1/2: corpus document frequencies", flush=True)
    for d, url, title, body in iter_docs(data_dir / "vkmarco-docs.tsv"):
        raw_fields = [tokenize(title), tokenize(body), tokenize(unquote(url))]
        raw_fields.append(raw_fields[1][:200])
        raw = raw_fields[0] + raw_fields[1]
        for mode in modes:
            if mode in special_totals:
                fields = document_fields(raw_fields, mode)
                special_totals[mode] += [len(ts) for ts in fields]
                tokens = fields[0] + fields[1]
            else:
                tokens = normalize(raw, mode)
            counts = Counter(tokens)
            matched = {t: c for t, c in counts.items() if t in vocabulary[mode]}
            df[mode].update(counts.keys() if "cosine" in kinds[mode] else matched.keys())
            cf[mode].update(matched)
        total_len += [
            len(tokenize(title)),
            len(tokenize(body)),
            len(tokenize(unquote(url))),
            min(200, len(tokenize(body))),
        ]
        n += 1
        if n % 10000 == 0:
            print(f"  {n} documents, {time.perf_counter() - start:.1f}s", flush=True)
    avg = np.maximum(total_len / max(n, 1), 1)
    result = dict(
        qids=qids,
        labels=labels,
        objects=objects,
        avg=avg,
        lengths=np.zeros((len(pairs), 4), np.float32),
        n_docs=np.array(n),
    )
    offsets = {}
    for mode in modes:
        sizes = np.array([len(set(qtokens[mode][q])) for q, _ in pairs])
        offsets[mode] = np.r_[0, np.cumsum(sizes)]
        result[f"{mode}_rows"] = np.repeat(np.arange(len(pairs), dtype=np.int32), sizes)
        shape = (int(sizes.sum()),)
        for name in ["title", "body", "url", "head", "idf", "pc", "qtf", "mask"]:
            result[f"{mode}_{name}"] = np.zeros(shape, np.float32)
        result[f"{mode}_cosine"] = np.zeros((len(pairs), 2), np.float64)
        result[f"{mode}_prox"] = np.zeros((len(pairs), 4), np.float32)
        result[f"{mode}_passage"] = np.zeros((len(pairs), 3), np.float32)
        result[f"{mode}_focus"] = np.zeros((len(pairs), 3), np.float32)
        if mode in special_totals:
            result[f"{mode}_avg"] = np.maximum(special_totals[mode] / max(n, 1), 1)
            result[f"{mode}_lengths"] = np.zeros((len(pairs), 4), np.float32)
    found = set()
    print("Pass 2/2: candidate term frequencies and proximity", flush=True)
    for doc_n, (d, url, title, body) in enumerate(iter_docs(data_dir / "vkmarco-docs.tsv"), 1):
        if d not in rows_by_doc:
            continue
        if d in found:
            raise ValueError(f"Duplicate document {d}")
        found.add(d)
        raw_fields = [tokenize(title), tokenize(body), tokenize(unquote(url))]
        raw_fields.append(raw_fields[1][:200])
        for i, q in rows_by_doc[d]:
            result["lengths"][i] = [len(ts) for ts in raw_fields]
        for mode in modes:
            fields = document_fields(raw_fields, mode)
            if mode in special_totals:
                for i, q in rows_by_doc[d]:
                    result[f"{mode}_lengths"][i] = [len(ts) for ts in fields]
            counters = [Counter(ts) for ts in fields]

            # Exact cosine TF-IDF, including ALL document terms in its norm.
            def idf_s(t):
                return math.log((n + 1) / (df[mode][t] + 1)) + 1

            if "cosine" in kinds[mode]:
                combined = counters[0] + counters[1]
                norm = math.sqrt(sum((c * idf_s(t)) ** 2 for t, c in combined.items()))
                lognorm = math.sqrt(
                    sum(((1 + math.log(c)) * idf_s(t)) ** 2 for t, c in combined.items())
                )
            for i, q in rows_by_doc[d]:
                qc = Counter(qtokens[mode][q])
                terms = list(qc)
                sl = slice(offsets[mode][i], offsets[mode][i + 1])
                for field, counts in zip(["title", "body", "url", "head"], counters):
                    result[f"{mode}_{field}"][sl] = [counts[t] for t in terms]
                result[f"{mode}_idf"][sl] = [
                    math.log1p((n - df[mode][t] + 0.5) / (df[mode][t] + 0.5)) for t in terms
                ]
                result[f"{mode}_pc"][sl] = [
                    max(cf[mode][t], 0.5) / max(special_totals.get(mode, total_len)[:2].sum(), 1)
                    for t in terms
                ]
                result[f"{mode}_qtf"][sl] = [qc[t] for t in terms]
                result[f"{mode}_mask"][sl] = 1
                if "cosine" in kinds[mode]:
                    qnorm = math.sqrt(sum((c * idf_s(t)) ** 2 for t, c in qc.items()))
                    numerator = sum(qc[t] * combined[t] * idf_s(t) ** 2 for t in terms)
                    lognum = sum(
                        qc[t] * (1 + math.log(combined[t])) * idf_s(t) ** 2
                        for t in terms
                        if combined[t]
                    )
                    result[f"{mode}_cosine"][i] = [
                        numerator / max(norm * qnorm, 1e-30),
                        lognum / max(lognorm * qnorm, 1e-30),
                    ]
                if prox_columns[mode] & {0, 1}:
                    result[f"{mode}_prox"][i, :2] = proximity(fields[0], qtokens[mode][q])
                if prox_columns[mode] & {2, 3}:
                    result[f"{mode}_prox"][i, 2:] = proximity(fields[1], qtokens[mode][q])
                if kinds[mode] & {"passage", "focus"}:
                    windows = best_passages(
                        fields[1],
                        terms,
                        result[f"{mode}_idf"][sl],
                        columns[mode],
                        return_focus=True,
                    )
                    result[f"{mode}_passage"][i] = windows[:3]
                    result[f"{mode}_focus"][i] = windows[3:]
        if doc_n % 10000 == 0:
            print(f"  {doc_n} documents, {time.perf_counter() - start:.1f}s", flush=True)
    missing = set(rows_by_doc) - found
    if missing:
        raise ValueError(f"Missing {len(missing)} documents: {sorted(missing)[:5]}")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **result)
    print(
        f"Features ready: {n} documents, {len(pairs)} pairs, {time.perf_counter() - start:.1f}s",
        flush=True,
    )
    return result


def score_component(f, spec):
    mode = spec.get("mode", "stem")
    kind = spec["kind"]

    def get(x):
        return f[f"{mode}_{x}"]

    if kind == "cosine":
        return get("cosine")[:, spec.get("log", 0)]
    if kind == "prox":
        return get("prox")[:, spec["column"]]
    if kind in {"passage", "focus"}:
        return get(kind)[:, spec["column"]]
    lengths = f.get(f"{mode}_lengths", f["lengths"])
    average = f.get(f"{mode}_avg", f["avg"])
    rows = get("rows") if f"{mode}_rows" in f else None

    def reduce_terms(values):
        return (
            values.sum(1)
            if rows is None
            else np.bincount(rows, weights=values, minlength=len(f["qids"]))
        )

    def field_length(j):
        return lengths[:, j : j + 1] if rows is None else lengths[rows, j]

    idf, mask = get("idf"), get("mask")
    field = spec.get("field", "body")
    col = {"title": 0, "body": 1, "url": 2, "head": 3}[field]
    tf = get(field)
    length = field_length(col)
    if kind == "coverage":
        return reduce_terms((tf > 0) * idf) / np.maximum(reduce_terms(idf), 1e-10)
    if kind == "lm":
        pc = np.maximum(get("pc"), 1e-30)
        mu = spec.get("mu", 1000)
        # Query-only collection terms cancel within each query.
        return reduce_terms(mask * (np.log1p(tf / (mu * pc)) - np.log1p(length / mu)))
    if kind == "jm":
        lam = spec.get("lambda", 0.2)
        pc = np.maximum(get("pc"), 1e-30)
        return reduce_terms(mask * np.log(lam + (1 - lam) * tf / (np.maximum(length, 1) * pc)))
    k1 = spec.get("k1", 1.2)
    b = spec.get("b", 0.75)
    if kind == "bm25f":
        tf = get("body") / np.maximum(1 - b + b * field_length(1) / average[1], 1e-10)
        for field_name, j, weight, bf in [
            ("title", 0, spec.get("title_weight", 3), spec.get("bt", 0.3)),
            ("url", 2, spec.get("url_weight", 0), 0),
            ("head", 3, spec.get("head_weight", 0), 0.5),
        ]:
            if weight:
                tf = tf + weight * get(field_name) / np.maximum(
                    1 - bf + bf * field_length(j) / average[j], 1e-10
                )
        saturation = tf / (tf + k1)
    else:
        saturation = tf / np.maximum(tf + k1 * (1 - b + b * length / average[col]), 1e-10)
    delta = spec.get("delta", 0)
    return reduce_terms(idf * ((k1 + 1) * saturation + delta * (tf > 0)))


def compact_features(f):
    """Remove zero padding of uncommon long queries from a legacy feature cache."""
    for mode in MODES:
        if f"{mode}_mask" not in f:
            continue
        if f"{mode}_rows" in f:
            continue
        active = f[f"{mode}_mask"] > 0
        f[f"{mode}_rows"] = np.nonzero(active)[0].astype(np.int32)
        for name in ["title", "body", "url", "head", "idf", "pc", "qtf", "mask"]:
            f[f"{mode}_{name}"] = f[f"{mode}_{name}"][active]
    return f


def select_features(f, selected):
    f = compact_features(f.copy())
    remap = np.full(len(selected), -1, dtype=np.int32)
    remap[selected] = np.arange(selected.sum())
    pair_keys = {"qids", "labels", "objects", "lengths", "content_lengths", "char_lengths"}
    pair_keys.update(
        f"{mode}_{name}" for mode in MODES for name in ["cosine", "prox", "passage", "focus"]
    )
    result = {k: v[selected] if k in pair_keys else v for k, v in f.items()}
    for mode in MODES:
        if f"{mode}_rows" not in f:
            continue
        rows = f[f"{mode}_rows"]
        keep = selected[rows]
        result[f"{mode}_rows"] = remap[rows[keep]]
        for name in ["title", "body", "url", "head", "idf", "pc", "qtf", "mask"]:
            result[f"{mode}_{name}"] = f[f"{mode}_{name}"][keep]
    return result


def group_normalize(scores, qids):
    """Query-local min-max scaling; never uses relevance labels."""
    _, inverse = np.unique(qids, return_inverse=True)
    lo = np.full(inverse.max() + 1, np.inf)
    hi = np.full_like(lo, -np.inf)
    np.minimum.at(lo, inverse, scores)
    np.maximum.at(hi, inverse, scores)
    return (scores - lo[inverse]) / np.maximum(hi[inverse] - lo[inverse], 1e-12)


def combine(f, config):
    scores = np.zeros(len(f["qids"]), np.float64)
    for entry in config["components"]:
        scores += entry["weight"] * group_normalize(score_component(f, entry["spec"]), f["qids"])
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--submission_file", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("best_config.json"))
    parser.add_argument("--cache_dir", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    f = build_features(
        args.data_dir,
        args.cache_dir,
        requested_specs=[entry["spec"] for entry in config["components"]],
    )
    scores = combine(f, config)
    selected = f["objects"] >= 0
    args.submission_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.submission_file, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["ObjectId", "Score"])
        writer.writerows(
            (int(oid), format(float(s), ".12g"))
            for oid, s in zip(f["objects"][selected], scores[selected])
        )
    print(f"Wrote {selected.sum()} rows; elapsed={time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
