"""Compare query-relative lexical features and two ranking objectives."""

import argparse
import json
from pathlib import Path

import numpy as np

from dense_pilot import recall
from solution import (BM25_GRID, Data, Evaluation, Formulas, feature_matrix, learn,
                      make_layout, paired_result, split_queries)


def relative_features(signals, groups):
    """Use tied percentiles and a normalized deficit from the best score."""
    result = np.empty((len(signals), 2 * signals.shape[1]), dtype=np.float32)
    for s, e in groups:
        values = signals[s:e]
        spread = np.maximum(np.ptp(values, axis=0), 1e-8)
        percentile = (values[:, None, :] < values[None, :, :]).sum(axis=1) / max(e-s-1, 1)
        result[s:e] = np.column_stack((percentile, (values.max(axis=0)-values)/spread))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    parser.add_argument('cache', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()

    data = Data(args.data)
    _, _, groups, labels, _, _, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    fit, dev, audit = (parts[part] for part in ('fit', 'dev', 'audit'))
    evaluation = Evaluation(groups, labels, ntrain)
    with np.load(args.cache) as cache:
        formulas = Formulas(dict(cache))
    params = max(BM25_GRID, key=lambda p: evaluation.metric(formulas.bm25f(*p), fit))
    bm25 = formulas.bm25f(*params)
    lexical, local = feature_matrix(formulas, bm25, groups)
    signals = np.column_stack((
        local[:, [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17]],
        formulas.bm25f(1.2, .55, 8.),
        formulas.bm25f(1.2, .55, 1.),
    ))
    relative = relative_features(signals, groups)
    del signals, formulas

    scores, choices = {'BM25F': bm25}, {}
    normalized_bm25 = evaluation.normalize(bm25)
    models = [('lexical', lexical), ('passages', local),
              ('relative', np.column_stack((local, relative))),
              ('rank_xendcg', local)]
    for name, features in models:
        objective = 'rank_xendcg' if name == 'rank_xendcg' else 'lambdarank'
        model = learn(features, groups, labels, fit, args.threads, objective=objective)
        grid = {}
        for rounds in (100, 200, 350):
            prediction = model.predict(features, num_iteration=rounds, num_threads=args.threads)
            normalized = evaluation.normalize(prediction)
            for weight in (.5, .75, 1.):
                grid[rounds, weight] = (1-weight)*normalized_bm25 + weight*normalized
        chosen = max(grid, key=lambda k: evaluation.metric(grid[k], dev))
        choices[name] = chosen
        scores[name] = grid[chosen]
        print(name, chosen, evaluation.metric(scores[name], dev), flush=True)
    baseline = evaluation.per_query(scores['passages'])[audit]
    methods = {}
    for name, prediction in scores.items():
        audit_result = paired_result(evaluation.per_query(prediction)[audit], baseline)
        audit_result['delta_vs_passages'] = audit_result.pop('delta_vs_bm25f')
        methods[name] = {
            'dev': evaluation.metric(prediction, dev), 'audit': audit_result,
            'recall10': recall(prediction, groups, labels, audit, 10),
            'recall24': recall(prediction, groups, labels, audit, 24),
        }
    args.report.write_text(json.dumps({'choices': choices, 'methods': methods}, indent=2) + '\n')


if __name__ == '__main__':
    main()
