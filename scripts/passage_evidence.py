"""Compare passage evidence for the frozen BGE reranker on fixed candidate sets."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from bge_depth import rerank
from dense_pilot import encode
from neural import CrossEncoder, shortlists_for, weighted_passage_start
from solution import Data, Evaluation, make_layout, paired_result, read_docs, split_queries, stem, tokenize


VARIANTS = ('lexical', 'semantic', 'complementary')


def window_starts(size, limit=8):
    # Exclude almost-empty tails but always include the last complete window.
    last = max(0, size - 96)
    starts = sorted(set(range(0, last + 1, 48)) | {last})
    if len(starts) <= limit:
        return starts
    return [starts[i] for i in np.linspace(0, len(starts)-1, limit, dtype=int)]


def paired_text(words, lexical_start, semantic_start):
    if semantic_start is None:
        return ' '.join(words[lexical_start:lexical_start + 96])
    spans = sorted((lexical_start, semantic_start))
    return ' … '.join(' '.join(words[start:start + 48]) for start in spans)


def read_prepared(path, keys, records):
    digest = hashlib.sha256()
    for key in keys:
        digest.update(key.encode() + b'\0')
    for qi, did in records:
        digest.update(f'{qi}:{did}\n'.encode())
    with np.load(path) as archive:
        if str(archive['layout_hash']) != digest.hexdigest():
            raise ValueError('Prepared data uses a different candidate layout')
        return archive['anchor'], archive['idf']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    parser.add_argument('prepared')
    parser.add_argument('bge')
    parser.add_argument('e5')
    parser.add_argument('report', type=Path)
    parser.add_argument('--confirm', type=Path)
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    data = Data(args.data)
    queries, records, groups, labels, _, _, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    anchor, idf = read_prepared(args.prepared, keys, records)
    terms = sorted({stem(term) for query in queries for term in query})
    weights = dict(zip(terms, idf, strict=True))
    # Exclude the 300 and 400 queries already exposed in earlier small pilots.
    old_rng = np.random.default_rng(2306)
    old_rng.choice(parts['dev'], 200, replace=False)
    old_audit = old_rng.choice(parts['audit'], 300, replace=False)
    remaining = sorted(set(parts['audit']) - set(old_audit))
    previously_evaluated = old_rng.choice(remaining, 400, replace=False)
    available = sorted(set(remaining) - set(previously_evaluated))
    rng = np.random.default_rng(1206)
    dev = sorted(rng.choice(parts['dev'], 200, replace=False))
    pilot_audit = sorted(rng.choice(available, 400, replace=False))
    selection = None
    if args.confirm:
        selection = json.loads(args.confirm.read_text())
        if selection['confirmation'] or selection['selected'] == 'lexical':
            raise ValueError('Expected an initial pilot with a non-baseline choice')
    audit = sorted(set(available) - set(pilot_audit)) if selection else pilot_audit
    indices = sorted(audit if selection else dev + audit)
    candidates = shortlists_for(anchor, groups, indices, max(e-s for s, e in groups))
    by_document = defaultdict(list)
    for rows in candidates.values():
        for row in rows:
            by_document[records[row][1]].append(row)
    layout = {qi: at for at, qi in enumerate(indices)}
    variants = ('lexical', selection['selected']) if selection else VARIANTS
    output = {name: np.full(len(records), np.nan, dtype=np.float32) for name in variants}

    bge = CrossEncoder(args.bge, 'cuda', 4)
    bge.model.half()
    e5_tokenizer = AutoTokenizer.from_pretrained(args.e5, local_files_only=True)
    e5 = AutoModel.from_pretrained(args.e5, local_files_only=True,
                                   dtype=torch.float16).eval().to('cuda')
    qtext = {i: ' '.join(queries[i][:64]) for i in indices}
    qstems = {i: list(map(stem, queries[i])) for i in indices}
    qvec = encode(['query: ' + qtext[i] for i in indices], e5_tokenizer, e5, 'cuda', 64)
    if not np.isfinite(qvec).all():
        raise ValueError('Non-finite E5 query embeddings')
    pending = []
    documents_done = 0
    counts = {'e5_windows': 0, 'bge_pairs': 0}
    timings = {'e5_seconds': 0., 'bge_seconds': 0.}
    start_time = time.monotonic()

    def flush():
        nonlocal documents_done
        if not pending:
            return
        e5_inputs = []
        for _, _, title, words, starts in pending:
            e5_inputs.extend(f'passage: {title}\n' + ' '.join(words[s:s + 48]) for s in starts)
        started = time.monotonic()
        embeddings = encode(e5_inputs, e5_tokenizer, e5, 'cuda', 128)
        timings['e5_seconds'] += time.monotonic() - started
        counts['e5_windows'] += len(embeddings)
        if not np.isfinite(embeddings).all():
            raise ValueError('Non-finite E5 document embeddings')
        pairs = {}
        destinations = []
        offset = 0
        for rows, stems, title, words, starts in pending:
            vectors = embeddings[offset:offset + len(starts)]
            offset += len(starts)
            for row in rows:
                query, _ = records[row]
                lexical_start = weighted_passage_start(stems, qstems[query], weights)
                similarities = vectors @ qvec[layout[query]]
                order = np.argsort(-similarities, kind='stable')
                semantic_start = starts[int(order[0])]
                # Require non-overlapping 48-word snippets for the packed variant.
                complement = next((starts[i] for i in order
                                   if abs(starts[i] - lexical_start) >= 48
                                   and len(words) - max(starts[i], lexical_start) >= 48), None)
                lead = ' '.join(words[:96])
                evidence = {
                    'lexical': ' '.join(words[lexical_start:lexical_start + 96]),
                    'semantic': ' '.join(words[semantic_start:semantic_start + 96]),
                    'complementary': paired_text(words, lexical_start, complement),
                }

                def slot(body):
                    pair = (qtext[query], f'{title}\n{body}')
                    return pairs.setdefault(pair, len(pairs))

                first = slot(lead)
                for name in variants:
                    destinations.append((name, row, first, slot(evidence[name])))

        inputs = list(pairs)
        started = time.monotonic()
        predictions = np.concatenate([bge.predict(inputs[i:i + 32])
                                      for i in range(0, len(inputs), 32)])
        timings['bge_seconds'] += time.monotonic() - started
        counts['bge_pairs'] += len(inputs)
        if not np.isfinite(predictions).all():
            raise ValueError('Non-finite BGE prediction')
        for name, row, first, second in destinations:
            output[name][row] = .5 * predictions[first] + .5 * predictions[second]
        documents_done += len(pending)
        if documents_done // 1024 != (documents_done-len(pending)) // 1024:
            print(f'Processed {documents_done} documents in {time.monotonic()-start_time:.0f}s', flush=True)
        pending.clear()

    for did, _, title, body in read_docs(data):
        if did not in by_document:
            continue
        words = tokenize(body)
        pending.append((by_document.pop(did), list(map(stem, words)),
                        ' '.join(title.split()[:48]), words, window_starts(len(words))))
        if len(pending) == 64:
            flush()
        if not by_document:
            break
    if by_document:
        raise ValueError(f'Missing {len(by_document)} candidate documents')
    flush()
    evaluation = Evaluation(groups, labels, ntrain)
    scores = {name: evaluation.per_query(rerank(anchor, values, candidates, 0.))
              for name, values in output.items()}
    selected = selection['selected'] if selection else max(variants, key=lambda name: scores[name][dev].mean())
    comparison = paired_result(scores[selected][audit], scores['lexical'][audit])
    comparison['delta_vs_lexical_passage'] = comparison.pop('delta_vs_bm25f')
    report = {
        'confirmation': selection is not None, 'selected': selected,
        'dev_queries': 0 if selection else len(dev), 'audit_queries': len(audit),
        'dev_ndcg10': None if selection else {name: float(v[dev].mean()) for name, v in scores.items()},
        'audit_control_ndcg10': float(scores['lexical'][audit].mean()),
        'selected_audit': comparison, 'documents': documents_done,
        'wall_seconds': time.monotonic() - start_time, **counts, **timings,
    }
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
