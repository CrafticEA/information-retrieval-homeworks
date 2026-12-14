"""Fielded lexical scores and query-dependent passages for VK MARCO."""

import math
import re
from collections import Counter
from functools import lru_cache
from urllib.parse import unquote, urlsplit

import numpy as np
import Stemmer


TOKEN = re.compile(r"[^\W_]+")
RU = Stemmer.Stemmer("russian")
EN = Stemmer.Stemmer("english")
STOP = set("и в во на по с со для от за к ко о об а но или у из до при это то the of a and in for on".split())
BODY_LIMIT = 48_000
WINDOW = 70
STRIDE = 35


def tokens(text):
    return TOKEN.findall(text.casefold().replace("ё", "е"))


@lru_cache(maxsize=250_000)
def stem(word):
    return (EN if word.isascii() else RU).stemWord(word)


def parse_document(line):
    doc, url, title, body = (line.rstrip(b"\r\n").split(b"\t", 3) + [b""] * 4)[:4]
    return (
        doc.decode("utf-8-sig"), url.decode("utf-8", "replace"),
        title[:4096].decode("utf-8", "ignore"), body[:BODY_LIMIT].decode("utf-8", "ignore"),
    )


def grams(words):
    return Counter(gram for word in words if word not in STOP for gram in trigrams(word))


@lru_cache(maxsize=150_000)
def trigrams(word):
    word = "^" + word + "$"
    return tuple(word[i:i + 3] for i in range(len(word) - 2))


def split_url(url):
    try:
        parts = urlsplit(url if "://" in url else "//" + url)
        host = (parts.hostname or "").removeprefix("www.")
        return host, tokens(unquote(host + " " + parts.path))
    except ValueError:
        return "", tokens(unquote(url))


def shortest_window(events, count):
    if count < 2:
        return 0.0
    counts = Counter()
    left = 0
    best = math.inf
    for pos, term in events:
        counts[term] += 1
        while len(counts) == count:
            start, first = events[left]
            best = min(best, pos - start + 1)
            counts[first] -= 1
            if not counts[first]:
                del counts[first]
            left += 1
    return count / best


def passage_evidence(body, query_weights):
    """Compare head evidence with overlapping body windows."""
    events = [(pos, word) for pos, word in enumerate(body) if word in query_weights]
    total = sum(query_weights.values()) or 1.0
    buckets = {}
    for pos, term in events:
        bucket = pos // STRIDE
        for start in range(max(0, bucket - WINDOW // STRIDE + 1), bucket + 1):
            counts = buckets.setdefault(start, Counter())
            counts[term] += 1
    best, start, coverage = 0.0, 0, 0.0
    for bucket, counts in sorted(buckets.items()):
        covered = sum(query_weights[term] for term in counts) / total
        score = sum(query_weights[term] * tf / (tf + 1) for term, tf in counts.items())
        score = score / total * covered
        if score > best:
            best, start, coverage = score, bucket * STRIDE, covered
    head = sum(query_weights[term] for term in {t for p, t in events if p < WINDOW}) / total
    first = events[0][0] if events else len(body)
    return [best, coverage, head, 1 / (1 + first / WINDOW),
            shortest_window(events, len(query_weights))], start


FEATURES = [
    "bm25f", "bm25f_title_heavy", "bm25_title", "bm25_body", "bm25_url",
    "bm25_head", "cover_title", "cover_body", "cover_url", "cover_head",
    "cover_any", "raw_title", "raw_body", "bigram_title", "bigram_body",
    "phrase_title", "phrase_body", "char_title_recall", "char_title_cosine",
    "char_head_recall", "char_head_cosine", "passage", "passage_coverage",
    "head_coverage", "early_match", "proximity", "title_length", "body_length",
    "url_length", "query_length", "query_idf", "numbers_title", "numbers_body",
    "query_in_host", "query_title_precision", "title_ratio",
]


def describe_query(query):
    raw = tokens(query)
    ordered = tuple(stem(t) for t in raw)
    important = tuple(dict.fromkeys(stem(t) for t in raw if t not in STOP))
    return raw, ordered, important or tuple(dict.fromkeys(ordered)), grams(raw)


def describe_document(url, title, body):
    raw_title = tokens(title)[:100]
    matches = list(TOKEN.finditer(body))[:2200]
    raw_body = [m.group().casefold().replace("ё", "е") for m in matches]
    host, url_words = split_url(url)
    fields = [tuple(stem(t) for t in field) for field in (raw_title, raw_body, url_words)]
    fields.append(fields[1][:120])
    counts = [Counter(field) for field in fields]
    return (
        fields, counts, [set(raw_title), set(raw_body)], [grams(raw_title), grams(raw_body[:100])],
        set(tokens(host)), host, matches,
    )


def score_pair(query, doc, idf, averages):
    raw, ordered, important, chars = query
    fields, counts, raw_sets, char_fields, host_tokens, _, _ = doc
    weights = {t: idf.get(t, 1.0) for t in important}
    total = sum(weights.values()) or 1.0
    lengths = [len(field) for field in fields]
    norms = [1 - b + b * n / avg for b, n, avg in zip((.35, .55, .25, .35), lengths, averages)]
    base, title_heavy = 0.0, 0.0
    bm, cover = [0.0] * 4, [0.0] * 4
    union = 0.0
    for term, weight in weights.items():
        tf = [field[term] / norm for field, norm in zip(counts, norms)]
        title, body, url, head = tf
        t1 = 2.8 * title + body + .4 * url + .4 * head
        t2 = 6 * title + .7 * body + .6 * url + .35 * head
        base += weight * t1 / (1.2 + t1)
        title_heavy += weight * t2 / (1.7 + t2)
        for i, t in enumerate(tf):
            bm[i] += weight * t / (1.2 + t)
            cover[i] += weight * bool(t)
        union += weight * any(tf)
    wanted = set(raw)
    exact = [len(wanted & field) / max(1, len(wanted)) for field in raw_sets]
    query_bigrams = set(zip(ordered, ordered[1:]))
    bigram = [
        len(query_bigrams.intersection(zip(field, field[1:]))) / max(1, len(query_bigrams))
        for field in fields[:2]
    ]
    phrase = [
        float(len(ordered) > 1 and (" " + " ".join(ordered) + " ") in (" " + " ".join(field) + " "))
        for field in fields[:2]
    ]
    char_scores = []
    for field in char_fields:
        overlap = sum(min(tf, field[t]) for t, tf in chars.items())
        dot = sum(tf * field[t] for t, tf in chars.items())
        denom = math.sqrt(sum(v * v for v in chars.values()) * sum(v * v for v in field.values()))
        char_scores.extend([overlap / max(1, chars.total()), dot / max(1, denom)])
    passage, start = passage_evidence(fields[1], weights)
    numbers = {t for t in raw if any(ch.isdecimal() for ch in t)}
    numeric = [len(numbers & field) / max(1, len(numbers)) for field in raw_sets]
    row = [
        base, title_heavy, *bm, *(value / total for value in cover), union / total, *exact,
        *bigram, *phrase, *char_scores, *passage, *(math.log1p(n) for n in lengths[:3]),
        len(raw), total / max(1, len(weights)), *numeric, len(wanted & host_tokens) / max(1, len(wanted)),
        len(wanted & raw_sets[0]) / max(1, len(raw_sets[0])),
        min(len(raw), lengths[0]) / max(1, len(raw), lengths[0]),
    ]
    return row, start


def query_relative(features, groups, hosts):
    from scipy.stats import rankdata

    columns = [FEATURES.index(name) for name in (
        "bm25f", "bm25_title", "bm25_body", "bm25_url", "cover_title",
        "raw_title", "char_title_cosine", "passage", "proximity", "body_length",
    )]
    extra = np.empty((len(features), 3 * len(columns) + 2), dtype=np.float32)
    for group in groups:
        values = features[group][:, columns]
        mean = values.mean(axis=0)
        above = values - mean
        maximum = values.max(axis=0)
        extra[group, :len(columns)] = (rankdata(values, axis=0) - 1) / max(1, len(values) - 1)
        extra[group, len(columns):2 * len(columns)] = above / np.maximum(values.std(axis=0), 1e-6)
        extra[group, 2 * len(columns):-2] = values - maximum
        local_hosts = hosts[group]
        frequencies = Counter(local_hosts)
        extra[group, -2] = [frequencies[host] / len(values) if host else 0 for host in local_hosts]
        extra[group, -1] = len(values)
    return np.column_stack((features, extra))
