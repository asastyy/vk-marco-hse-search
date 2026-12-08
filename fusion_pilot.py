"""Paired BGE/Qwen pilot with held-out confirmation before scaling."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dense_pilot import reciprocal_ranks
from neural import CrossEncoder, score_shortlist
from qwen_reranker import QwenReranker
from solution import (
    Data, Evaluation, make_layout, paired_result, read_docs, split_queries, stem, tokenize,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    parser.add_argument('idf', type=Path, help='term and IDF arrays from the official corpus')
    parser.add_argument('bge_weights', type=Path)
    parser.add_argument('qwen_weights', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--pilot-config', type=Path)
    parser.add_argument('--submission', type=Path)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.pilot_config and not args.full:
        parser.error('--pilot-config requires --full')

    if args.submission and not args.full:
        parser.error('submission generation requires full confirmation')

    import torch

    data = Data(args.data)
    queries, records, groups, labels, objects, object_rows, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    rng = np.random.default_rng(2306)
    pilot_dev = sorted(rng.choice(parts['dev'], 200, replace=False))
    pilot_audit = sorted(rng.choice(parts['audit'], 300, replace=False))
    dev = pilot_dev
    if args.pilot_config:
        audit = sorted(set(parts['audit']) - set(pilot_audit))
    else:
        audit = parts['audit'] if args.full else pilot_audit
    pilot_weight = None
    if args.pilot_config:
        pilot = json.loads(args.pilot_config.read_text())
        if pilot['full'] or not pilot['advance']:
            raise ValueError('Pilot did not meet the promotion criterion')
        pilot_weight = float(pilot['qwen_weight'])
    indices = sorted(dev + audit)
    lists = {i: range(*groups[i]) for i in indices}
    with np.load(args.idf) as archive:
        terms = sorted({stem(term) for query in queries for term in query})
        if 'terms' in archive:
            if terms != archive['terms'].tolist():
                raise ValueError('IDF vocabulary differs from the current corpus layout')
        else:
            digest = hashlib.sha256()
            for key in keys:
                digest.update(key.encode() + b'\0')
            for qi, did in records:
                digest.update(f'{qi}:{did}\n'.encode())
            if str(archive['layout_hash']) != digest.hexdigest():
                raise ValueError('Prepared IDF uses a different candidate layout')
        weights = dict(zip(terms, archive['idf'], strict=True))
    bge = CrossEncoder(args.bge_weights, 'cuda:0', 4)
    bge.model.half()
    qwen_device = 'cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0'
    qwen = QwenReranker(args.qwen_weights, qwen_device)
    def score_models(models, candidates):
        def run(encoders):
            return score_shortlist(
                encoders, read_docs(data), queries, records, candidates, tokenize, stem,
                args.batch_size, passage_weights=weights, include_plain=False,
            )

        if len(models) == 1 or qwen_device == 'cuda:0':
            return run(models)
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(run, models))

    logits = score_models([bge, qwen], lists)
    bge_scores, qwen_scores = [
        reciprocal_ranks(.5 * matrix[:, 0] + .5 * matrix[:, 2], groups, indices)
        for matrix in logits
    ]
    evaluation = Evaluation(groups, labels, ntrain)

    def fusion(weight):
        return (1 - weight) * bge_scores + weight * qwen_scores

    def metric(weight):
        return evaluation.metric(fusion(weight), dev)

    weight = (pilot_weight if pilot_weight is not None else
              max((0., .15, .3, .5, .7, 1.), key=metric))
    base = evaluation.per_query(bge_scores)[audit]
    results = {}
    for name, share in [('BGE', 0.), ('Qwen', 1.), ('dev_selected', weight)]:
        result = paired_result(evaluation.per_query(fusion(share))[audit], base)
        result['delta_vs_bge'] = result.pop('delta_vs_bm25f')
        results[name] = {'dev_ndcg10': metric(share), 'audit': result}
    # Require a positive CI on the pilot before the full run uses GPU time.
    advance = weight > 0 and results['dev_selected']['audit']['ci95'][0] > 0
    report = {'full': args.full, 'dev_n': len(dev), 'audit_n': len(audit),
              'qwen_weight': weight, 'advance': advance, 'results': results}
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    if args.submission:
        test = list(range(ntrain, len(groups)))
        test_lists = {i: range(*groups[i]) for i in test}
        models = [bge] if weight == 0 else [qwen] if weight == 1 else [bge, qwen]
        test_logits = score_models(models, test_lists)
        test_ranks = [
            reciprocal_ranks(.5 * matrix[:, 0] + .5 * matrix[:, 2], groups, test)
            for matrix in test_logits
        ]
        prediction = test_ranks[0]
        if len(test_ranks) == 2:
            prediction = (1-weight)*test_ranks[0] + weight*test_ranks[1]
        scores = np.zeros(len(records), dtype=int)
        for left, right in groups[ntrain:]:
            order = np.argsort(-prediction[left:right], kind='stable')
            scores[left + order] = np.arange(right-left, 0, -1)
        with args.submission.open('w', newline='', encoding='utf-8') as out:
            writer = csv.writer(out)
            writer.writerow(('ObjectId', 'Score'))
            writer.writerows((oid, scores[object_rows[oid]]) for oid, _, _ in objects)
    else:
        print('Full confirmation required before producing a submission CSV', flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
