"""Evaluate additional semantic and lexical signals against BGE on matched queries."""
import argparse
import json
from pathlib import Path

import numpy as np

from dense_pilot import reciprocal_ranks
from neural import CrossEncoder, score_shortlist
from solution import Data, Evaluation, make_layout, paired_result, read_docs, split_queries, stem, tokenize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    parser.add_argument('weights')
    parser.add_argument('idf')
    parser.add_argument('signals')
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    data = Data(args.data)
    queries, records, groups, labels, _, _, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    with np.load(args.signals) as archive:
        dev, audit, rows = (archive[name].tolist() for name in ('dev', 'audit', 'rows'))
        indices = sorted(dev + audit)
        if (not set(dev) <= set(parts['dev']) or not set(audit) <= set(parts['audit']) or
                rows != [row for i in indices for row in range(*groups[i])]):
            raise ValueError('Signals do not match the validation layout')
        if archive['keys'].tolist() != [keys[i] for i in indices]:
            raise ValueError('Query texts do not match')
        if archive['docs'].tolist() != [records[row][1] for row in rows]:
            raise ValueError('Documents do not match')
        signals = {}
        for name in ('e5', 'bm25f'):
            raw = np.zeros(len(records))
            raw[rows] = archive[name]
            if not np.isfinite(raw).all():
                raise ValueError(f'Invalid {name} scores')
            signals[name] = reciprocal_ranks(raw, groups, indices)
    with np.load(args.idf) as archive:
        idf = dict(zip(archive['terms'], archive['idf'], strict=True))
    encoder = CrossEncoder(args.weights, 'cuda', 4)
    encoder.model.half()
    shortlist = {i: range(*groups[i]) for i in indices}
    logits = score_shortlist(encoder, read_docs(data), queries, records, shortlist,
                            tokenize, stem, 32, passage_weights=idf, include_plain=False)
    bge = reciprocal_ranks(.5 * logits[:, 0] + .5 * logits[:, 2], groups, indices)
    evaluation = Evaluation(groups, labels, ntrain)

    def fuse(weights):
        e5, lexical = weights
        return (1-e5-lexical)*bge + e5*signals['e5'] + lexical*signals['bm25f']

    configs = [(e5, lexical) for e5 in (0., .1, .2, .35, .5) for lexical in (0., .1, .2)]
    dev_scores = {config: evaluation.metric(fuse(config), dev) for config in configs}
    selected = max(dev_scores, key=dev_scores.get)
    base = evaluation.per_query(bge)[audit]
    chosen = paired_result(evaluation.per_query(fuse(selected))[audit], base)
    chosen['delta_vs_bge'] = chosen.pop('delta_vs_bm25f')
    report = {'selected_weights': {'e5': selected[0], 'bm25f': selected[1]},
              'dev_queries': len(dev), 'audit_queries': len(audit),
              'bge_dev': dev_scores[(0., 0.)], 'bge_audit': float(base.mean()),
              'selected_dev': dev_scores[selected], 'selected_audit': chosen}
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
