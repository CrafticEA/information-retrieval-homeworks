#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ДЗ 1. Индексация и булев поиск — шаблон решения.

Запуск:
    ./solution.py --build_index --index_dir=index PATH-TO-DATA
    ./solution.py --submission_file=submission.csv --index_dir=index PATH-TO-DATA
"""

import argparse
import csv
import heapq
import json
import os
import sqlite3
import sys
import tempfile
from array import array
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from timeit import default_timer as timer

from nltk import tokenize


def preprocess(text):
    """Токенизация и нормализация. НЕ МЕНЯЙТЕ эту функцию:
    ей же размечен эталон на Kaggle."""
    tokenizer = tokenize.RegexpTokenizer(r'\w+')
    tokens = tokenizer.tokenize(text)
    return [token.lower() for token in tokens]


FORMAT_VERSION = 1
BLOCK_DOCUMENTS = 1000
CACHE_BYTES = 4 * 1024 * 1024


def encode_number(value):
    """Variable Byte: старший бит отмечает последний байт числа."""
    if value < 0:
        raise ValueError('Variable Byte cannot encode negative integers')
    result = bytearray()
    while value >= 128:
        result.append(value & 127)
        value >>= 7
    result.append(value | 128)
    return result


def encode_postings(postings):
    result = bytearray()
    previous = 0
    for position, doc_id in enumerate(postings):
        if doc_id < 0 or (position and doc_id <= previous):
            raise ValueError('Postings must be strictly increasing nonnegative integers')
        result.extend(encode_number(doc_id - previous))
        previous = doc_id
    return result


def decode_postings(data):
    result = array('I')
    previous = value = shift = 0
    for byte in data:
        value |= (byte & 127) << shift
        if byte & 128:
            previous += value
            result.append(previous)
            value = shift = 0
        else:
            shift += 7
            if shift > 28:
                raise ValueError('Invalid 32-bit Variable Byte posting')
    if shift:
        raise ValueError('Truncated Variable Byte posting')
    return result


def intersect(left, right):
    if len(left) > len(right):
        left, right = right, left
    result = array('I')
    if not left or not right:
        return result
    if len(right) > 8 * len(left):
        position = 0
        for doc_id in left:
            position = bisect_left(right, doc_id, position)
            if position == len(right):
                break
            if right[position] == doc_id:
                result.append(doc_id)
        return result
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        if a == b:
            result.append(a)
            i += 1
            j += 1
        elif a < b:
            i += 1
        else:
            j += 1
    return result


def union(left, right):
    result = array('I')
    previous = None
    for doc_id in heapq.merge(left, right):
        if doc_id != previous:
            result.append(doc_id)
            previous = doc_id
    return result


def configure_database(connection):
    connection.execute('PRAGMA cache_size = -2048')
    connection.execute('PRAGMA temp_store = FILE')
    connection.execute('PRAGMA mmap_size = 0')


def read_tsv(path, fields):
    # Табуляции внутри Body остаются в последнем поле.
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        for line_number, line in enumerate(source, 1):
            row = line.rstrip('\r\n').split('\t', fields - 1)
            if len(row) != fields:
                raise ValueError(f'{path}:{line_number}: expected {fields} tab-separated fields')
            if not row[0]:
                raise ValueError(f'{path}:{line_number}: empty identifier')
            yield row


def read_csv(path, required_fields):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(required_fields) <= set(reader.fieldnames):
            raise ValueError(f'{path}: required columns {required_fields}')
        for row in reader:
            if None in row or any(row[key] is None or row[key] == '' for key in required_fields):
                raise ValueError(f'{path}:{reader.line_num}: malformed CSV row')
            yield row


def flush_block(connection, block, block_id):
    connection.executemany(
        'INSERT INTO chunks(term, block_id, df, data) VALUES (?, ?, ?, ?)',
        ((term, block_id, len(postings), encode_postings(postings))
         for term, postings in block.items()),
    )
    connection.commit()
    block.clear()


def build_index(data_dir, index_dir):
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.build-', dir=index_dir) as temporary:
        temporary = Path(temporary)
        dictionary_path = temporary / 'dictionary.sqlite3'
        with closing(sqlite3.connect(dictionary_path)) as dictionary, closing(
            sqlite3.connect(temporary / 'chunks.sqlite3')
        ) as chunks:
            configure_database(dictionary)
            configure_database(chunks)
            chunks.execute('PRAGMA journal_mode = OFF')
            chunks.execute('PRAGMA synchronous = OFF')
            dictionary.executescript('''
                CREATE TABLE documents (
                    external_id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE terms (
                    term TEXT PRIMARY KEY, df INTEGER NOT NULL,
                    offset INTEGER NOT NULL, length INTEGER NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;
            ''')
            chunks.execute('''CREATE TABLE chunks (
                term TEXT, block_id INTEGER, df INTEGER, data BLOB
            )''')
            block = defaultdict(lambda: array('I'))
            document_count = 0
            for external_id, _url, title, body in read_tsv(
                Path(data_dir) / 'vkmarco-docs.tsv', 4
            ):
                ordinal = document_count
                dictionary.execute('INSERT INTO documents VALUES (?, ?)', (external_id, ordinal))
                for term in set(preprocess(title + ' ' + body)):
                    block[term].append(ordinal)
                document_count += 1
                if document_count % BLOCK_DOCUMENTS == 0:
                    flush_block(chunks, block, document_count // BLOCK_DOCUMENTS)
                    dictionary.commit()
            if block:
                flush_block(chunks, block, document_count // BLOCK_DOCUMENTS + 1)
            dictionary.commit()
            rows = chunks.execute('SELECT term, df, data FROM chunks ORDER BY term, block_id')
            with (temporary / 'postings.bin').open('wb') as output:
                current_term = None
                frequency = last_document = start_offset = 0
                term_count = posting_count = 0
                for term, df, data in rows:
                    if term != current_term:
                        if current_term is not None:
                            dictionary.execute('INSERT INTO terms VALUES (?, ?, ?, ?)',
                                               (current_term, frequency, start_offset,
                                                output.tell() - start_offset))
                            term_count += 1
                            posting_count += frequency
                        current_term, frequency = term, 0
                        last_document, start_offset = 0, output.tell()
                    # Первое число блока абсолютное; пересчитываем его разность.
                    first = shift = consumed = 0
                    for byte in data:
                        first |= (byte & 127) << shift
                        consumed += 1
                        if byte & 128:
                            break
                        shift += 7
                    output.write(encode_number(first - last_document))
                    output.write(data[consumed:])
                    last_document = decode_postings(data)[-1]
                    frequency += df
                if current_term is not None:
                    dictionary.execute('INSERT INTO terms VALUES (?, ?, ?, ?)',
                                       (current_term, frequency, start_offset,
                                        output.tell() - start_offset))
                    term_count += 1
                    posting_count += frequency
            metadata = {'format_version': FORMAT_VERSION, 'documents': document_count,
                        'terms': term_count, 'postings': posting_count,
                        'compression': 'd-gaps + little-endian Variable Byte (stop bit 1)',
                        'tokenization': 'course preprocess, Title + Body; no URL'}
            dictionary.executemany('INSERT INTO metadata VALUES (?, ?)',
                                   ((key, json.dumps(value)) for key, value in metadata.items()))
            dictionary.commit()
        os.replace(temporary / 'postings.bin', index_dir / 'postings.bin')
        os.replace(dictionary_path, index_dir / 'dictionary.sqlite3')
        (index_dir / 'stats.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False))


class BooleanIndex:
    def __init__(self, index_dir):
        path = Path(index_dir)
        self.connection = sqlite3.connect((path / 'dictionary.sqlite3').resolve().as_uri() + '?mode=ro',
                                         uri=True)
        configure_database(self.connection)
        metadata = dict(self.connection.execute('SELECT key, value FROM metadata'))
        if json.loads(metadata['format_version']) != FORMAT_VERSION:
            self.connection.close()
            raise ValueError('Unsupported index format; rebuild the index')
        self.document_count = json.loads(metadata['documents'])
        self.postings = (path / 'postings.bin').open('rb')

    def close(self):
        self.postings.close()
        self.connection.close()

    def document_ordinal(self, external_id):
        row = self.connection.execute('SELECT ordinal FROM documents WHERE external_id = ?',
                                      (external_id,)).fetchone()
        if row is None:
            raise ValueError(f'Unknown document id: {external_id}')
        return row[0]

    def read_postings(self, offset, length):
        self.postings.seek(offset)
        data = self.postings.read(length)
        if len(data) != length:
            raise ValueError('Truncated postings file; rebuild the index')
        return decode_postings(data)

    def search(self, text, operator='AND'):
        if operator not in ('AND', 'OR'):
            raise ValueError('operator must be AND or OR')
        terms = set(preprocess(text))
        if not terms:
            # all([]) == True, any([]) == False.
            return array('I', range(self.document_count)) if operator == 'AND' else array('I')
        descriptors = []
        for term in terms:
            row = self.connection.execute('SELECT df, offset, length FROM terms WHERE term = ?',
                                          (term,)).fetchone()
            if row is None:
                if operator == 'AND':
                    return array('I')
            else:
                descriptors.append(row)
        descriptors.sort()
        if not descriptors:
            return array('I')
        _, offset, length = descriptors[0]
        result = self.read_postings(offset, length)
        for _, offset, length in descriptors[1:]:
            if operator == 'AND' and not result:
                break
            postings = self.read_postings(offset, length)
            result = intersect(result, postings) if operator == 'AND' else union(result, postings)
        return result


def array_bytes(values):
    if sys.byteorder == 'big':
        values = array('I', values)
        values.byteswap()
    return values.tobytes()


def from_array_bytes(data):
    values = array('I')
    values.frombytes(data)
    if sys.byteorder == 'big':
        values.byteswap()
    return values


def peak_memory_bytes():
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not get_memory(current_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return counters.PeakWorkingSetSize
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024


class ResultCache:
    def __init__(self, connection):
        self.connection = connection
        self.cache = OrderedDict()
        self.size = 0

    def get(self, query_id):
        if query_id in self.cache:
            self.cache.move_to_end(query_id)
            return self.cache[query_id]
        row = self.connection.execute('SELECT docs FROM results WHERE query_id = ?',
                                      (query_id,)).fetchone()
        if row is None:
            raise ValueError(f'Unknown query id: {query_id}')
        values = from_array_bytes(row[0])
        size = sys.getsizeof(values) + sys.getsizeof(query_id) + 160
        while self.cache and self.size + size > CACHE_BYTES:
            key, removed = self.cache.popitem(last=False)
            self.size -= sys.getsizeof(removed) + sys.getsizeof(key) + 160
        if size <= CACHE_BYTES:
            self.cache[query_id] = values
            self.size += size
        return values


def make_submission(data_dir, index_dir, submission_file):
    data_dir = Path(data_dir)
    destination = Path(submission_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(BooleanIndex(index_dir)) as index, tempfile.TemporaryDirectory(
        prefix='.submission-', dir=destination.parent
    ) as temporary, closing(sqlite3.connect(Path(temporary) / 'results.sqlite3')) as results:
        configure_database(results)
        results.execute('PRAGMA journal_mode = OFF')
        results.executescript('''
            CREATE TABLE results(query_id TEXT PRIMARY KEY, docs BLOB) WITHOUT ROWID;
            CREATE TABLE labels(object_id TEXT PRIMARY KEY, label INTEGER) WITHOUT ROWID;
        ''')
        query_count = 0
        for query_id, text in read_tsv(data_dir / 'vkmarco-doceval-queries.tsv', 2):
            results.execute('INSERT INTO results VALUES (?, ?)',
                            (query_id, array_bytes(index.search(text))))
            query_count += 1
        results.commit()
        cache = ResultCache(results)
        ordinal = lru_cache(maxsize=8192)(index.document_ordinal)
        object_count = positive_count = 0
        temporary_output = Path(temporary) / 'submission.csv'
        with temporary_output.open('w', encoding='utf-8', newline='') as output:
            writer = csv.writer(output, lineterminator='\n')
            writer.writerow(['ObjectId', 'Label'])
            for row in read_csv(data_dir / 'objects.csv', ('ObjectId', 'QueryId', 'DocumentId')):
                matches = cache.get(row['QueryId'])
                doc_id = ordinal(row['DocumentId'])
                position = bisect_left(matches, doc_id)
                label = int(position < len(matches) and matches[position] == doc_id)
                results.execute('INSERT INTO labels VALUES (?, ?)', (row['ObjectId'], label))
                writer.writerow([row['ObjectId'], label])
                object_count += 1
                positive_count += label
            results.commit()
        sample_path = data_dir / 'sample_submission.csv'
        if sample_path.is_file():
            ordered_output = Path(temporary) / 'ordered.csv'
            with ordered_output.open('w', encoding='utf-8', newline='') as output:
                writer = csv.writer(output, lineterminator='\n')
                writer.writerow(['ObjectId', 'Label'])
                for row in read_csv(sample_path, ('ObjectId', 'Label')):
                    label = results.execute('DELETE FROM labels WHERE object_id = ? RETURNING label',
                                            (row['ObjectId'],)).fetchone()
                    if label is None:
                        raise ValueError(f'Unknown or duplicate sample ObjectId: {row["ObjectId"]}')
                    writer.writerow([row['ObjectId'], label[0]])
                if results.execute('SELECT 1 FROM labels LIMIT 1').fetchone():
                    raise ValueError('sample_submission.csv is missing objects')
            temporary_output = ordered_output
        os.replace(temporary_output, destination)
        ordinal.cache_clear()
        print(json.dumps({'queries': query_count, 'objects': object_count,
                          'positive_labels': positive_count}))


def main():
    parser = argparse.ArgumentParser(description='Boolean retrieval homework solution')
    parser.add_argument('--submission_file', help='куда записать сабмишн для Kaggle')
    parser.add_argument('--build_index', action='store_true', help='режим построения индекса')
    parser.add_argument('--index_dir', required=True, help='папка с индексом')
    parser.add_argument('--search', help='поисковый запрос')
    parser.add_argument('--operator', choices=('AND', 'OR'), default='AND')
    parser.add_argument('--metrics_file', help='JSON с замерами')
    parser.add_argument('data_dir', help='папка с данными соревнования')
    args = parser.parse_args()
    if args.build_index and (args.submission_file or args.search is not None):
        parser.error('--build_index cannot be combined with --submission_file or --search')
    if args.search is not None and args.submission_file:
        parser.error('--search cannot be combined with --submission_file')
    start = timer()
    if args.build_index:
        build_index(args.data_dir, args.index_dir)
    elif args.search is not None:
        with closing(BooleanIndex(args.index_dir)) as index:
            for doc_id in index.search(args.search, args.operator):
                print(index.connection.execute('SELECT external_id FROM documents WHERE ordinal = ?',
                                               (int(doc_id),)).fetchone()[0])
    else:
        if not args.submission_file:
            parser.error('в режиме генерации сабмишна нужен --submission_file')
        if args.operator != 'AND':
            parser.error('Kaggle requires AND; OR is available only with --search')
        make_submission(args.data_dir, args.index_dir, args.submission_file)
    elapsed = timer() - start
    print(f'finished, elapsed = {elapsed:.3f}', file=sys.stderr)
    if args.metrics_file:
        metrics = {'mode': 'build' if args.build_index else 'search' if args.search is not None
                   else 'submission', 'elapsed_seconds': elapsed,
                   'peak_memory_bytes': peak_memory_bytes(), 'platform': sys.platform,
                   'python': sys.version.split()[0],
                   'index_bytes': sum(path.stat().st_size for path in Path(args.index_dir).iterdir()
                                      if path.is_file())}
        metrics_path = Path(args.metrics_file)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
