#!/usr/bin/env python3
"""VK MARCO candidate reranking and offline evaluation."""

import argparse
import csv
import hashlib
import inspect
import io
import zipfile
import json
import math
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import local
from urllib.parse import unquote

import numpy as np
import snowballstemmer

TOKEN = re.compile(r"(?u)\b\w\w+\b")
THREAD_STEMMER = local()


def tokenize(text):
    return TOKEN.findall(text.lower().replace('ё', 'е'))


@lru_cache(maxsize=1000000)
def stem(word):
    if not hasattr(THREAD_STEMMER, 'instance'):
        THREAD_STEMMER.instance = snowballstemmer.stemmer('russian')
    return THREAD_STEMMER.instance.stemWord(word)


class Data:
    """Read the official ZIP directly or use an extracted directory."""

    def __init__(self, path):
        self.path = Path(path)
        self.archive = zipfile.ZipFile(path) if self.path.is_file() else None
        self.members = {Path(name).name: name for name in self.archive.namelist()} if self.archive else {}

    def open(self, name):
        if self.archive:
            return io.TextIOWrapper(self.archive.open(self.members[name]), encoding='utf-8-sig')
        return (self.path / name).open(encoding='utf-8-sig', newline='')


def read_queries(data, name):
    result = {}
    with data.open(name) as source:
        for line in source:
            qid, text = line.rstrip('\r\n').split('\t', 1)
            if int(qid) in result:
                raise ValueError(f'Duplicate query {qid} in {name}')
            result[int(qid)] = text
    return result


def read_qrels(data):
    result = defaultdict(dict)
    with data.open('vkmarco-doctrain-qrels.tsv') as source:
        for line in source:
            qid, _, did, label = line.split()
            if did in result[int(qid)] or int(label) not in range(4):
                raise ValueError(f'Invalid qrel {qid}/{did}/{label}')
            result[int(qid)][did] = int(label)
    return result


def read_docs(data):
    with data.open('vkmarco-docs.tsv') as source:
        for line in source:
            fields = line.rstrip('\r\n').split('\t', 3)
            yield fields + [''] * (4 - len(fields))


def make_layout(data):
    train = read_queries(data, 'vkmarco-doctrain-queries.tsv')
    test = read_queries(data, 'vkmarco-doceval-queries.tsv')
    qrels = read_qrels(data)
    with data.open('objects.csv') as f:
        objects = [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId'])
                   for r in csv.DictReader(f)]
    if len({r[0] for r in objects}) != len(objects):
        raise ValueError('Duplicate ObjectId')
    if train.keys() & test.keys():
        raise ValueError('Shared train/test QueryId')
    if len({(qid, did) for _, qid, did in objects}) != len(objects):
        raise ValueError('Duplicate test candidate pair')
    test_candidates = defaultdict(list)
    for oid, qid, did in objects:
        test_candidates[qid].append((oid, did))
    groups, records, queries, labels, object_to_row, keys = [], [], [], [], {}, []
    ntrain = len(qrels)
    for split, mapping in [('train', train), ('test', test)]:
        ids = sorted(qrels if split == 'train' else test_candidates)
        for qid in ids:
            if qid not in mapping:
                raise ValueError(f'Missing query {split}/{qid}')
            qi = len(queries)
            queries.append(tokenize(mapping[qid]))
            keys.append(" ".join(re.findall(r"\w+", mapping[qid].lower().replace("ё", "е"))))
            start = len(records)
            candidates = ([(None, d) for d in sorted(qrels[qid])]
                          if split == 'train' else sorted(test_candidates[qid]))
            for oid, did in candidates:
                if oid is not None:
                    object_to_row[oid] = len(records)
                records.append((qi, did))
                labels.append(qrels[qid][did] if split == 'train' else -1)
            groups.append((start, len(records)))
    if ntrain < 2:
        raise ValueError('At least two labelled queries are required')
    return queries, records, groups, np.array(labels), objects, object_to_row, ntrain, keys


def evidence(positions, wanted, window):
    """Maximum distinct query-term coverage and earliest matching token."""
    hits = sorted((position, term) for term in wanted for position in positions.get(term, ()))
    counts = Counter()
    left = best = 0
    for right, term in hits:
        counts[term] += 1
        while right - hits[left][0] >= window:
            old = hits[left][1]
            counts[old] -= 1
            if counts[old] == 0:
                del counts[old]
            left += 1
        best = max(best, len(counts))
    return best / max(len(wanted), 1), math.log1p(hits[0][0]) if hits else -1


def build_statistics(data, queries, records, groups):
    """Stream full pages and retain per-candidate frequencies of query terms.

    Document frequencies count the union of title and body once per page.
    Collection frequencies and zone lengths use every document in the corpus.
    """
    n = len(records)
    query_stems = [[stem(w) for w in q] for q in queries]
    qs = [sorted(set(q)) for q in query_stems]
    qr = [sorted(set(q)) for q in queries]
    vocab = {t: i for i, t in enumerate(sorted({t for q in qs for t in q}))}
    raw_vocab = {t: i for i, t in enumerate(sorted({t for q in qr for t in q}))}
    offsets = np.zeros(n + 1, dtype=np.int64)
    roffsets = np.zeros(n + 1, dtype=np.int64)
    for i, (qi, _) in enumerate(records):
        offsets[i + 1] = offsets[i] + len(qs[qi])
        roffsets[i + 1] = roffsets[i] + len(qr[qi])
    term_ids = np.empty(offsets[-1], dtype=np.int32)
    raw_ids = np.empty(roffsets[-1], dtype=np.int32)
    qtf = np.empty(offsets[-1], dtype=np.float64)
    raw_qtf = np.empty(roffsets[-1], dtype=np.float64)
    doc_rows = defaultdict(list)
    for i, (qi, did) in enumerate(records):
        s, r = slice(offsets[i], offsets[i+1]), slice(roffsets[i], roffsets[i+1])
        term_ids[s] = [vocab[t] for t in qs[qi]]
        raw_ids[r] = [raw_vocab[t] for t in qr[qi]]
        ct, cr = Counter(query_stems[qi]), Counter(queries[qi])
        qtf[s] = [ct[t] for t in qs[qi]]
        raw_qtf[r] = [cr[t] for t in qr[qi]]
        doc_rows[did].append(i)
    title_tf = np.zeros(len(term_ids))
    body_tf = np.zeros(len(term_ids))
    raw_tf = np.zeros(len(raw_ids))
    raw_title_tf = np.zeros(len(raw_ids))
    lengths = np.zeros((n, 2))
    phrase = np.zeros((n, 2))
    urlmatch = np.zeros(n)
    df = Counter()
    cf = Counter()
    local = np.zeros((n, 5), dtype=np.float32)
    totals = np.zeros(2)
    found_docs = set()
    count = 0
    for did, url, title, body in read_docs(data):
        rt, rb = tokenize(title), tokenize(body)
        raw_counts = None
        # Cache stems by word, not by occurrence.
        st, sb = [stem(t) for t in rt], [stem(t) for t in rb]
        ct, cb = Counter(st), Counter(sb)
        doc_terms = ct.keys() | cb.keys()
        df.update(t for t in doc_terms if t in vocab)
        cf.update({t: ct[t] + cb[t] for t in doc_terms if t in vocab})
        totals += [len(rt), len(rb)]
        count += 1
        if did in doc_rows:
            if did in found_docs:
                raise ValueError(f'Duplicate document {did}')
            found_docs.add(did)
            rt_counts = Counter(rt)
            raw_counts = rt_counts + Counter(rb)
            positions = defaultdict(list)
            for pos, token in enumerate(sb):
                if token in vocab:
                    positions[token].append(pos)
            su = set(stem(t) for t in tokenize(unquote(url)))
            # Build bigrams once for a page even if it has multiple queries.
            bt, bb = set(zip(st, st[1:])), set(zip(sb, sb[1:]))
            lead = set(sb[:128])
            for row in doc_rows[did]:
                qi = records[row][0]
                s = slice(offsets[row], offsets[row+1])
                r = slice(roffsets[row], roffsets[row+1])
                title_tf[s] = [ct[t] for t in qs[qi]]
                body_tf[s] = [cb[t] for t in qs[qi]]
                raw_tf[r] = [raw_counts[t] for t in qr[qi]]
                raw_title_tf[r] = [rt_counts[t] for t in qr[qi]]
                lengths[row] = [len(rt), len(rb)]
                bigrams = set(zip(query_stems[qi], query_stems[qi][1:]))
                if bigrams:
                    phrase[row] = [len(bigrams & bt)/len(bigrams), len(bigrams & bb)/len(bigrams)]
                local[row] = (*evidence(positions, qs[qi], 32),
                              evidence(positions, qs[qi], 128)[0],
                              min(len(positions.get(t, ())) for t in qs[qi]) if qs[qi] else 0,
                              sum(t in lead for t in qs[qi]) / max(1, len(qs[qi])))
                urlmatch[row] = len(set(qs[qi]) & su) / max(1, len(qs[qi]))
        if count % 10000 == 0:
            print(f'Indexed {count} documents', flush=True)
    missing = doc_rows.keys() - found_docs
    if missing:
        raise ValueError(f'{len(missing)} candidate documents missing, e.g. {sorted(missing)[:3]}')
    if count == 0:
        raise ValueError('Empty document corpus')
    dfv = np.array([df[t] for t in vocab], dtype=float)
    cfv = np.array([cf[t] for t in vocab], dtype=float)
    return dict(offsets=offsets, roffsets=roffsets, term_ids=term_ids, raw_ids=raw_ids,
                qtf=qtf, raw_qtf=raw_qtf, title_tf=title_tf, body_tf=body_tf,
                raw_tf=raw_tf, raw_title_tf=raw_title_tf, lengths=lengths,
                phrase=phrase, urlmatch=urlmatch, df=dfv, cf=cfv, N=np.array(count),
                average=totals/count, total_length=np.array(totals.sum()),
                local=local)


class Formulas:
    def __init__(self, a):
        self.a = a
        self.n = len(a['lengths'])
        self.row = np.repeat(np.arange(self.n), np.diff(a['offsets']))
        self.idf = np.log1p((float(a['N']) - a['df'] + .5)/(a['df']+.5))[a['term_ids']]
        self.pc = np.maximum(a['cf'][a['term_ids']], .5) / max(float(a['total_length']), 1)
        self.lt = a['lengths'][self.row, 0] / max(a['average'][0], 1e-9)
        self.lb = a['lengths'][self.row, 1] / max(a['average'][1], 1e-9)
        self.tf = a['title_tf'] + a['body_tf']

    def add(self, x):
        return np.bincount(self.row, weights=x, minlength=self.n)

    def bm25f(self, k1=1.2, b=.75, wt=3., bt=.3):
        a = self.a
        tw = a['body_tf'] / (1-b+b*self.lb) + wt*a['title_tf']/(1-bt+bt*self.lt)
        return self.add(self.idf * (k1+1)*tw/(k1+tw) * a['qtf'])

    def bm25(self, field, k1=1.2, b=.75):
        if field == 'body':
            tf, length = self.a['body_tf'], self.lb
        elif field == 'title':
            tf, length = self.a['title_tf'], self.lt
        else:
            tf = self.tf
            length = self.a['lengths'][self.row].sum(axis=1) / max(self.a['average'].sum(), 1e-9)
        return self.add(self.idf * (k1+1)*tf/(tf+k1*(1-b+b*length))*self.a['qtf'])

    def lm(self, mu):
        # Query-constant sum log P(t|C) is omitted; rankings are identical.
        length = self.a['lengths'].sum(axis=1)[self.row]
        return self.add((np.log1p(self.tf/(mu*self.pc)) - np.log1p(length/mu))*self.a['qtf'])

    def coverage(self, field):
        tf = self.a['title_tf'] if field == 'title' else self.tf
        return self.add(self.idf*(tf > 0))/np.maximum(self.add(self.idf), 1e-30)


class Evaluation:
    def __init__(self, groups, labels, ntrain):
        self.groups = groups
        self.ntrain = ntrain
        width = max(e-s for s, e in groups[:ntrain])
        self.indices = np.zeros((ntrain, width), dtype=np.int64)
        self.mask = np.zeros((ntrain, width), dtype=bool)
        self.gains = np.zeros((ntrain, width))
        for i, (s, e) in enumerate(groups[:ntrain]):
            self.indices[i, :e-s] = np.arange(s, e)
            self.mask[i, :e-s] = True
            self.gains[i, :e-s] = 2.**labels[s:e]-1
        self.k = min(10, width)
        self.discount = 1/np.log2(np.arange(2, self.k+2))
        self.ideal = (np.sort(self.gains, axis=1)[:, ::-1][:, :self.k]*self.discount).sum(axis=1)

    def per_query(self, scores):
        scores2d = np.where(self.mask, scores[self.indices], -np.inf)
        # Candidate rows have deterministic order; test rows use ObjectId order.
        order = np.argsort(-scores2d, axis=1, kind='stable')[:, :self.k]
        dcg = (np.take_along_axis(self.gains, order, axis=1)*self.discount).sum(axis=1)
        return np.divide(dcg, self.ideal, out=np.zeros_like(dcg), where=self.ideal > 0)

    def metric(self, scores, subset=None):
        v = self.per_query(scores)
        return float(v.mean() if subset is None else v[subset].mean())

    def normalize(self, scores):
        # Min-max within the query, with zero for a constant signal.
        out = np.zeros_like(scores)
        for s, e in self.groups:
            x = scores[s:e]
            out[s:e] = (x-x.min()) / max(float(np.ptp(x)), 1e-12)
        return out



BM25_GRID = [
    (k1, b, title)
    for k1 in (0.6, 1.2, 2.0)
    for b in (0.25, 0.55, 0.85)
    for title in (1.0, 3.0, 8.0)
]
MODELS = ('BM25F', 'LambdaRank', 'LambdaRank + passages')


def split_queries(keys, ntrain):
    """Group repeated normalized texts and exclude exact train/eval matches."""
    test_texts = set(keys[ntrain:])
    parts = defaultdict(list)
    duplicates = 0
    for i, key in enumerate(keys[:ntrain]):
        if key in test_texts:
            duplicates += 1
            continue
        digest = hashlib.blake2b(key.encode(), digest_size=8, person=b'vkmarco-v1').digest()
        bucket = int.from_bytes(digest, 'little') % 100
        parts['fit' if bucket < 70 else 'dev' if bucket < 85 else 'audit'].append(i)
    if not all(parts[name] for name in ('fit', 'dev', 'audit')):
        raise ValueError('Empty split. Supply more labelled queries.')
    return parts, duplicates


def feature_matrix(formulas, baseline, groups):
    a = formulas.a
    rrow = np.repeat(np.arange(formulas.n), np.diff(a['roffsets']))
    raw_count = np.maximum(1, np.diff(a['roffsets']))
    raw_title = np.bincount(rrow, weights=a['raw_title_tf'] > 0, minlength=formulas.n) / raw_count
    raw_all = np.bincount(rrow, weights=a['raw_tf'] > 0, minlength=formulas.n) / raw_count
    coverage = formulas.coverage('title')
    full_coverage = formulas.coverage('both')
    query_strength = formulas.add(formulas.idf)
    evaluator = Evaluation(groups, np.zeros(formulas.n, dtype=int), 1)
    lexical = np.column_stack((
        baseline, evaluator.normalize(baseline), formulas.bm25('title', b=.35),
        formulas.bm25('body'), formulas.lm(1000), coverage, full_coverage,
        raw_title, raw_all, a['phrase'][:, 0], a['phrase'][:, 1], a['urlmatch'],
        np.log1p(a['lengths']), np.diff(a['offsets']), query_strength,
    )).astype(np.float32)
    local = np.column_stack((
        lexical, a['local'], evaluator.normalize(a['local'][:, 0]),
        a['local'][:, 0] * full_coverage,
        a['local'][:, 2] - a['local'][:, 0],
    )).astype(np.float32)
    return lexical, local


def learn(features, groups, labels, queries, threads, rounds=350, objective='lambdarank'):
    import lightgbm as lgb

    sizes = [groups[i][1] - groups[i][0] for i in queries]
    rows = np.concatenate([np.arange(*groups[i]) for i in queries])
    model = lgb.LGBMRanker(
        objective=objective, metric='ndcg', label_gain=[0, 1, 3, 7],
        lambdarank_truncation_level=13, n_estimators=rounds, learning_rate=.05,
        num_leaves=31, min_child_samples=80, colsample_bytree=.9,
        reg_lambda=2., random_state=42, deterministic=True, force_col_wise=True,
        n_jobs=threads, verbosity=-1,
    )
    model.fit(features[rows], labels[rows], group=sizes)
    return model


def paired_result(values, baseline, seed=42):
    delta = np.asarray(values) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(3000)])
    return {
        'ndcg10': float(np.mean(values)),
        'delta_vs_bm25f': float(delta.mean()),
        'ci95': np.quantile(boot, [.025, .975]).tolist(),
        'wins': int(np.sum(delta > 1e-12)),
        'losses': int(np.sum(delta < -1e-12)),
    }


def cache_signature(data):
    paths = [data.path] if data.archive else [data.path / name for name in (
        'vkmarco-docs.tsv', 'vkmarco-doctrain-queries.tsv',
        'vkmarco-doceval-queries.tsv', 'vkmarco-doctrain-qrels.tsv', 'objects.csv')]
    source = '\n'.join(inspect.getsource(func) for func in (
        Data, tokenize, stem, read_queries, read_qrels, make_layout, read_docs, evidence, build_statistics))
    hasher = hashlib.sha256((TOKEN.pattern + source + str(np.__version__)).encode())
    for path in paths:
        stat = path.stat()
        hasher.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', help='official ZIP or unpacked dataset directory')
    parser.add_argument('--submission_file', required=True, type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--neural_weights', type=Path, help='local pinned cross-encoder snapshot')
    parser.add_argument('--neural_device', default='auto')
    parser.add_argument('--neural_batch_size', type=int, default=32)
    parser.add_argument('--neural_depth', type=int, default=15)
    parser.add_argument('--fixed_passage', action='store_true', help='write the fixed 50/50 passage variant')
    parser.add_argument('--weighted_passage_ablation', action='store_true')
    parser.add_argument('--fixed_weighted_passage', action='store_true')
    parser.add_argument('--neural_fp16', action='store_true')
    args = parser.parse_args()
    if args.fixed_passage and args.fixed_weighted_passage:
        parser.error('choose one fixed passage configuration')
    if args.neural_depth < 10:
        parser.error('--neural_depth must be at least 10')
    if (args.fixed_passage or args.weighted_passage_ablation or args.fixed_weighted_passage or args.neural_fp16) and not args.neural_weights:
        parser.error('passage ablations require --neural_weights')
    start = time.monotonic()
    data = Data(args.data)
    queries, records, groups, labels, objects, object_rows, ntrain, keys = make_layout(data)
    parts, duplicates = split_queries(keys, ntrain)
    print(f'Splits: { {name: len(ids) for name, ids in parts.items()} }; '
          f'train/eval duplicate text: {duplicates}', flush=True)
    cache = None
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
        cache = args.cache / f'{cache_signature(data)}.npz'
    if cache and cache.exists():
        with np.load(cache) as archive:
            stats = dict(archive)
    else:
        stats = build_statistics(data, queries, records, groups)
        if cache:
            with NamedTemporaryFile(dir=cache.parent, suffix='.npz', delete=False) as temp:
                temporary = Path(temp.name)
            try:
                np.savez(temporary, **stats)
                temporary.replace(cache)
            finally:
                temporary.unlink(missing_ok=True)

    evaluation = Evaluation(groups, labels, ntrain)
    formulas = Formulas(stats)
    fit, dev, audit = (parts[part] for part in ('fit', 'dev', 'audit'))
    params = max(BM25_GRID, key=lambda p: evaluation.metric(formulas.bm25f(*p), fit))
    baseline = formulas.bm25f(*params)
    lexical, local = feature_matrix(formulas, baseline, groups)
    features = dict(zip(MODELS[1:], (lexical, local)))
    predictions = {MODELS[0]: baseline}
    iterations = {}
    for name, matrix in features.items():
        model = learn(matrix, groups, labels, fit, args.threads)
        candidates = {
            n: model.predict(matrix, num_iteration=n, num_threads=args.threads)
            for n in (100, 200, 350)
        }
        chosen = max(candidates, key=lambda n: evaluation.metric(candidates[n], dev))
        iterations[name] = chosen
        predictions[name] = candidates[chosen]

    blends = {}
    baseline_normalized = evaluation.normalize(baseline)
    for name in features:
        # Blend within each query to reduce reliance on a noisy learnt signal.
        for weight in (.25, .5, .75):
            blends[f'BM25F + {name} ({weight:g})'] = (name, weight)
    for blend, (name, weight) in blends.items():
        predictions[blend] = ((1 - weight) * baseline_normalized
                              + weight * evaluation.normalize(predictions[name]))
    selected = max(predictions, key=lambda name: evaluation.metric(predictions[name], dev))
    retained = set(MODELS) | {selected}
    dev_grid = {name: evaluation.metric(prediction, dev) for name, prediction in predictions.items()}
    predictions = {name: result for name, result in predictions.items() if name in retained}
    lexical_selected = selected
    if selected == MODELS[0]:
        final = baseline
    else:
        name, weight = blends.get(selected, (selected, 1.))
        model = learn(features[name], groups, labels, sorted(fit + dev), args.threads,
                      rounds=iterations[name])
        final = model.predict(features[name], num_threads=args.threads)
        if weight < 1:
            final = (1 - weight) * baseline_normalized + weight * evaluation.normalize(final)
    neural_selection = None
    if args.neural_weights:
        from neural import CrossEncoder, rerank, score_shortlist, shortlists_for

        from time import perf_counter
        neural_start = perf_counter()
        anchor = predictions[selected].copy()
        anchor[groups[ntrain][0]:] = final[groups[ntrain][0]:]
        shortlists = shortlists_for(anchor, groups, dev + audit + list(range(ntrain, len(groups))), args.neural_depth)
        encoder = CrossEncoder(args.neural_weights, args.neural_device, args.threads)
        if args.neural_fp16:
            if not encoder.device.startswith('cuda'):
                parser.error('--neural_fp16 requires CUDA')
            encoder.model.half()
        passage_weights = None
        if args.weighted_passage_ablation or args.fixed_weighted_passage:
            vocabulary = sorted({stem(term) for q in queries for term in q})
            idf = np.log1p((float(stats['N']) - stats['df'] + .5) / (stats['df'] + .5))
            passage_weights = dict(zip(vocabulary, idf, strict=True))
        scored = score_shortlist(
            encoder, read_docs(data), queries, records, shortlists, tokenize, stem,
            args.neural_batch_size, passage_weights=passage_weights,
        )
        configs = {}
        for variant in ('lead', 'passage'):
            for weight in (.25, .5, .75, 1.):
                pred = rerank(anchor, scored, shortlists, variant, weight)
                name = f'Neural {variant} w={weight}'
                configs[name] = (evaluation.metric(pred, dev), variant, weight)
            candidate = max((name for name in configs if name.startswith(f'Neural {variant} ')),
                            key=lambda name: configs[name][0])
            _, _, weight = configs[candidate]
            predictions[candidate] = rerank(anchor, scored, shortlists, variant, weight)
        if args.weighted_passage_ablation:
            control = rerank(anchor, scored, shortlists, 'passage', 1.)
            predictions['Fixed passage 50/50'] = control
            for variant in ('passage', 'weighted'):
                mixtures = {
                    share: rerank(anchor, scored, shortlists, variant, 1., passage_share=share)
                    for share in (.25, .5, .75, 1.)
                }
                share = max(mixtures, key=lambda key: evaluation.metric(mixtures[key], dev))
                predictions[f'{variant} tuned share={share}'] = mixtures[share]
            predictions['Weighted passage 50/50'] = rerank(anchor, scored, shortlists, 'weighted', 1.)
        selected = max(predictions, key=lambda name: evaluation.metric(predictions[name], dev))
        if args.fixed_passage:
            selected = 'Fixed passage 50/50'
            predictions[selected] = rerank(anchor, scored, shortlists, 'passage', 1.)
        if args.fixed_weighted_passage:
            selected = 'Weighted passage 50/50'
            predictions[selected] = rerank(anchor, scored, shortlists, 'weighted', 1.)
        if selected in configs or selected not in retained:
            final = predictions[selected]
        neural_selection = {
            'shortlist_depth': args.neural_depth, 'device': encoder.device,
            'runtime_seconds': perf_counter() - neural_start,
            'dev_grid': {name: config[0] for name, config in configs.items()},
        }

    print(f'Frozen on dev: {selected}', flush=True)
    base_audit = evaluation.per_query(baseline)[audit]
    results = {}
    for name, prediction in predictions.items():
        results[name] = {
            'dev_ndcg10': evaluation.metric(prediction, dev),
            'audit': paired_result(evaluation.per_query(prediction)[audit], base_audit),
        }
    if args.weighted_passage_ablation:
        control_audit = evaluation.per_query(predictions['Fixed passage 50/50'])[audit]
        for name, values in predictions.items():
            if name.startswith(('Weighted passage', 'weighted tuned', 'passage tuned')):
                comparison = paired_result(evaluation.per_query(values)[audit], control_audit)
                comparison['delta_vs_fixed_passage'] = comparison.pop('delta_vs_bm25f')
                results[name]['paired_vs_fixed_passage'] = comparison
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    known_documents = {records[row][1] for qi in fit for row in range(*groups[qi])}
    audit_slices = defaultdict(list)
    for pos, qi in enumerate(audit):
        left, right = groups[qi]
        audit_slices['short_queries' if len(queries[qi]) <= 2 else 'long_queries'].append(pos)
        if all(records[row][1] not in known_documents for row in range(left, right)):
            audit_slices['no_candidate_seen_in_fit'].append(pos)
    passage_ablation = paired_result(
        evaluation.per_query(predictions[MODELS[2]])[audit],
        evaluation.per_query(predictions[MODELS[1]])[audit],
    )
    selected_audit = evaluation.per_query(predictions[selected])[audit]
    slices = {
        name: {'queries': len(index), **paired_result(selected_audit[index], base_audit[index])}
        for name, index in audit_slices.items()
    }
    label_counts = {
        name: np.bincount(
            np.concatenate([labels[s:e] for s, e in (groups[i] for i in ids)]), minlength=4
        ).tolist()
        for name, ids in parts.items()
    }
    if not np.isfinite(final).all():
        raise ValueError('Non-finite prediction')

    # Encode a deterministic order within each query, even when raw scores tie.
    ranks = np.empty(len(records), dtype=np.int64)
    for left, right in groups[ntrain:]:
        order = np.argsort(-final[left:right], kind='stable')
        ranks[left + order] = np.arange(right - left, 0, -1)
    with args.submission_file.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('ObjectId', 'Score'))
        writer.writerows((oid, ranks[object_rows[oid]]) for oid, _, _ in objects)
    if args.report:
        improvements = selected_audit - base_audit
        cases = []
        extremes = np.argsort(improvements, kind='stable')
        for pos in list(extremes[:5]) + list(extremes[-5:][::-1]):
            qi = audit[pos]
            left, right = groups[qi]
            top10 = {}
            for name in dict.fromkeys((MODELS[0], selected)):
                rows = left + np.argsort(-predictions[name][left:right], kind='stable')[:10]
                top10[name] = [int(labels[row]) for row in rows]
            cases.append({'query': keys[qi], 'delta': float(improvements[pos]), 'grades': top10})
        report = {
            'split_counts': {name: len(ids) for name, ids in parts.items()},
            'train_excluded_exact_eval_matches': duplicates,
            'train_pairs': sum(e - s for s, e in groups[:ntrain]),
            'test_pairs': len(objects),
            'corpus_documents': int(stats['N']),
            'bm25f_parameters': dict(zip(('k1', 'body_b', 'title_weight'), params)),
            'selected': selected, 'lexical_selected': lexical_selected,
            'neural': neural_selection, 'iterations': iterations, 'results': results,
            'dev_grid': dev_grid, 'selected_audit_slices': slices, 'label_counts': label_counts,
            'audit_cases': cases, 'passage_ablation': passage_ablation,
            'wall_seconds': time.monotonic() - start,
        }
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    import sys

    if sys.argv[1:2] == ['--bge-depth']:
        from bge_depth import main as depth_main

        del sys.argv[1]
        depth_main()
    else:
        main()
