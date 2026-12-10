"""Tune BGE depth and score fusion on dev, then evaluate the frozen policy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from neural import CrossEncoder, score_shortlist, shortlists_for
from solution import (
    Data, Evaluation, Formulas, build_statistics, feature_matrix, learn, make_layout,
    paired_result, read_docs, split_queries, stem, tokenize,
)


def rerank(anchor, logits, lists, lexical_weight):
    result = anchor.copy()
    for rows in lists.values():
        neural = logits[rows]
        order = np.argsort(-neural, kind='stable')
        if lexical_weight:
            neural_rank = np.empty(len(rows))
            neural_rank[order] = np.arange(len(rows), 0, -1)
            order = np.argsort(-((1 - lexical_weight) * neural_rank +
                                 lexical_weight * np.arange(len(rows), 0, -1)), kind='stable')
        result[rows[order]] = anchor[rows].max() + np.arange(len(rows), 0, -1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--submission', type=Path)
    parser.add_argument('--prepare-output', type=Path)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--encoder', choices=('bge', 'qwen'), default='bge')
    args = parser.parse_args()
    if args.prepare_output and args.prepared:
        parser.error('use one prepared-data mode')
    if not args.prepare_output and not all((args.weights, args.report, args.submission)):
        parser.error('scoring requires --weights, --report and --submission')
    data = Data(args.data)
    queries, records, groups, labels, objects, object_rows, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    fit, dev, audit = (parts[name] for name in ('fit', 'dev', 'audit'))
    test = list(range(ntrain, len(groups)))
    vocabulary = sorted({stem(term) for query in queries for term in query})
    digest = hashlib.sha256()
    for key in keys:
        digest.update(key.encode() + b'\0')
    for qi, did in records:
        digest.update(f'{qi}:{did}\n'.encode())
    layout_hash = digest.hexdigest()
    if args.prepared:
        with np.load(args.prepared) as prepared:
            if str(prepared['layout_hash']) != layout_hash:
                raise ValueError('Prepared data uses a different candidate layout')
            anchor, idf = prepared['anchor'], prepared['idf']
    else:
        statistics = build_statistics(data, queries, records, groups)
        formula = Formulas(statistics)
        _, features = feature_matrix(formula, formula.bm25f(2., .25, 8.), groups)
        anchor = learn(features, groups, labels, fit, 4, rounds=100).predict(features, num_threads=4)
        test_start = groups[ntrain][0]
        final = learn(features, groups, labels, sorted(fit + dev), 4, rounds=100)
        anchor[test_start:] = final.predict(features[test_start:], num_threads=4)
        idf = np.log1p((float(statistics['N']) - statistics['df'] + .5) /
                       (statistics['df'] + .5))
        del features, formula, statistics
    if args.prepare_output:
        np.savez_compressed(args.prepare_output, layout_hash=layout_hash, anchor=anchor, idf=idf)
        print('Prepared candidates and IDF', len(anchor), len(idf), flush=True)
        return
    weights = dict(zip(vocabulary, idf, strict=True))
    if args.encoder == 'qwen':
        import torch
        from qwen_reranker import DualQwenReranker, QwenReranker

        encoder = (DualQwenReranker(args.weights) if torch.cuda.device_count() >= 2
                   else QwenReranker(args.weights))
    else:
        encoder = CrossEncoder(args.weights, 'cuda', 4)
        encoder.model.half()
    probe = encoder.predict([
        ('как заменить батарейку', 'Чтобы заменить батарейку, снимите крышку ключа.'),
        ('как заменить батарейку', 'Расписание матчей на субботу.'),
    ])
    if not np.isfinite(probe).all():
        raise ValueError('Model preflight returned non-finite scores')
    print(args.encoder, 'preflight', probe.tolist(), flush=True)
    ids = dev + audit + test
    max_depth = max(groups[i][1] - groups[i][0] for i in ids)
    all_rows = shortlists_for(anchor, groups, ids, max_depth)
    scored = score_shortlist(
        encoder, read_docs(data), queries, records, all_rows, tokenize, stem,
        args.batch_size, passage_weights=weights, include_plain=False,
    )
    evaluation = Evaluation(groups, labels, ntrain)
    # Run the development grid on dev queries only; leave audit for the fixed comparison.
    dev_lists = {
        depth: {i: all_rows[i][:top] for i in dev}
        for depth, top in (('24', 24), ('32', 32), ('all', max_depth))
    }

    def aggregate(share):
        return (1 - share) * scored[:, 0] + share * scored[:, 2]

    control = ('24', .5, 0.)
    grid = {}
    chosen = control
    for share in (.5, .25, .75, 1.):
        logits = aggregate(share)
        for depth, rows in dev_lists.items():
            for weight in (0., .1, .2):
                config = (depth, share, weight)
                grid[config] = evaluation.metric(rerank(anchor, logits, rows, weight), dev)
                if grid[config] > grid[chosen]:
                    chosen = config

    def score(config, query_ids):
        depth, share, weight = config
        top = max_depth if depth == 'all' else int(depth)
        lists = {i: all_rows[i][:top] for i in query_ids}
        return rerank(anchor, aggregate(share), lists, weight)

    base_audit = evaluation.per_query(score(control, audit))[audit]
    results = []
    for config in dict.fromkeys((control, ('32', .5, 0.), ('all', .5, 0.), chosen)):
        audit_scores = evaluation.per_query(score(config, audit))[audit]
        comparison = paired_result(audit_scores, base_audit)
        comparison['delta_vs_top24'] = comparison.pop('delta_vs_bm25f')
        results.append({
            'config': config, 'dev': grid[config], 'audit': comparison,
        })
    prediction = score(chosen, test)
    ranks = np.empty(len(records), dtype=int)
    for left, right in groups[ntrain:]:
        order = np.argsort(-prediction[left:right], kind='stable')
        ranks[left + order] = np.arange(right-left, 0, -1)
    with args.submission.open('w', newline='', encoding='utf-8') as dest:
        writer = csv.writer(dest)
        writer.writerow(('ObjectId', 'Score'))
        writer.writerows((oid, ranks[object_rows[oid]]) for oid, _, _ in objects)
    report = {
        'encoder': args.encoder, 'selected': chosen, 'audit_queries': len(audit), 'dev_queries': len(dev),
        'test_objects': len(objects), 'results': results,
        'config_fields': ['depth', 'weighted_passage_share', 'lexical_rank_share'],
    }
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
