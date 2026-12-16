"""Tune BGE depth and score fusion on dev, then evaluate the frozen policy."""
import argparse
import csv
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
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    encoder = CrossEncoder(args.weights, 'cuda', 4)
    encoder.model.half()
    print('BGE preflight', encoder.predict([('как заменить батарейку', 'инструкция по замене')]), flush=True)
    data = Data(args.data)
    queries, records, groups, labels, objects, object_rows, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    fit, dev, audit = (parts[name] for name in ('fit', 'dev', 'audit'))
    statistics = build_statistics(data, queries, records, groups)
    formula = Formulas(statistics)
    _, features = feature_matrix(formula, formula.bm25f(2., .25, 8.), groups)
    anchor = learn(features, groups, labels, fit, 4, rounds=100).predict(features, num_threads=4)
    test = list(range(ntrain, len(groups)))
    test_start = groups[ntrain][0]
    final = learn(features, groups, labels, sorted(fit + dev), 4, rounds=100)
    anchor[test_start:] = final.predict(features[test_start:], num_threads=4)
    vocabulary = sorted({stem(term) for query in queries for term in query})
    idf = np.log1p((float(statistics['N']) - statistics['df'] + .5) /
                   (statistics['df'] + .5))
    weights = dict(zip(vocabulary, idf, strict=True))
    del features, formula, statistics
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
        'selected': chosen, 'audit_queries': len(audit), 'dev_queries': len(dev),
        'test_objects': len(objects), 'results': results,
        'config_fields': ['depth', 'weighted_passage_share', 'lexical_rank_share'],
    }
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
