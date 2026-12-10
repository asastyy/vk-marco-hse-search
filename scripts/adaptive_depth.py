"""Offline test of adaptive reranking depth. No predictions are uploaded."""
import argparse
import json
from pathlib import Path

import numpy as np

from solution import (
    Data, Evaluation, Formulas, build_statistics, cache_signature, feature_matrix,
    learn, make_layout, paired_result, read_docs, split_queries, stem, tokenize,
)
from neural import CrossEncoder, rerank, score_shortlist, shortlists_for


def uncertainty(anchor, baseline, groups, query_ids):
    signals = {key: {} for key in ('margin', 'band', 'disagreement')}
    for qi in query_ids:
        a, b = groups[qi]
        values = anchor[a:b]
        order = np.argsort(-values, kind='stable')
        ranked = values[order]
        scale = max(np.ptp(ranked), 1e-12)
        if len(order) <= 15:
            continue
        signals['margin'][qi] = -(ranked[14] - ranked[15]) / scale
        signals['band'][qi] = -(ranked[11] - ranked[min(19, len(order) - 1)]) / scale
        baseline_top = np.argsort(-baseline[a:b], kind='stable')[:15]
        signals['disagreement'][qi] = 1 - len(set(order[:15]) & set(baseline_top)) / 15
    return signals


def oracle_scores(anchor, labels, shortlists):
    result = anchor.copy()
    for rows in shortlists.values():
        ordered = rows[np.argsort(-labels[rows], kind='stable')]
        result[ordered] = anchor[rows].max() + np.arange(len(rows), 0, -1)
    return result


def compare(values, calls, dev, audit, signals):
    """Select gate on dev under 25% extra candidate evaluations; score once on audit."""
    small, large = values
    count_small, count_large = calls
    extra = count_large - count_small
    selected = {}
    for name, scores in signals.items():
        dev_signal = [scores[q] for q in dev if q in scores]
        if not dev_signal:
            continue
        for percentile in (50, 60, 70, 75, 80, 85, 90, 95):
            threshold = float(np.percentile(dev_signal, percentile))
            mask = np.array([scores.get(q, -np.inf) >= threshold for q in range(len(small))])
            dev_calls = int((count_small[dev] + extra[dev] * mask[dev]).sum())
            if dev_calls > 1.25 * count_small[dev].sum():
                continue
            value = float(np.where(mask[dev], large[dev], small[dev]).mean())
            if not selected or value > selected['dev'] or (value == selected['dev'] and dev_calls < selected['dev_calls']):
                selected = dict(gate=name, percentile=percentile, threshold=threshold, dev=value,
                                dev_calls=dev_calls, mask=mask)
    if not selected or selected['dev'] <= float(small[dev].mean()):
        selected = dict(gate='fixed15', dev=float(small[dev].mean()),
                        dev_calls=int(count_small[dev].sum()), mask=np.zeros(len(small), dtype=bool))
    mask = selected.pop('mask')
    delta = paired_result(np.where(mask[audit], large[audit], small[audit]), small[audit])
    delta['delta_vs_fixed15'] = delta.pop('delta_vs_bm25f')
    fraction = extra[audit].sum()
    random_rate = float((extra[audit] * mask[audit]).sum() / fraction) if fraction else 0.
    selected.update(audit=delta, audit_calls=int((count_small[audit]+extra[audit]*mask[audit]).sum()),
                    audit_expanded=int(mask[audit].sum()),
                    random_equal_cost_audit=float((small[audit] + random_rate * (large[audit] - small[audit])).mean()))
    return dict(fixed15=dict(dev=float(small[dev].mean()), audit=float(small[audit].mean()),
                             audit_calls=int(count_small[audit].sum())),
                fixed24=dict(dev=float(large[dev].mean()), audit=float(large[audit].mean()),
                             audit_calls=int(count_large[audit].sum())), adaptive=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--sample-per-split', type=int,
                        help='optional uniform diagnostic sample selected before scoring')
    args = parser.parse_args()
    data = Data(args.data)
    queries, records, groups, labels, _, _, ntrain, keys = make_layout(data)
    split, _ = split_queries(keys, ntrain)
    dev, audit = (np.array(split[name]) for name in ('dev', 'audit'))
    if args.sample_per_split is not None:
        if not 1 <= args.sample_per_split <= min(len(dev), len(audit)):
            parser.error('--sample-per-split must fit in both splits')
        rng = np.random.default_rng(81042)
        dev = np.sort(rng.choice(dev, args.sample_per_split, replace=False))
        audit = np.sort(rng.choice(audit, args.sample_per_split, replace=False))
    ids = np.r_[dev, audit]
    if args.cache:
        with np.load(args.cache / (cache_signature(data) + '.npz')) as cached:
            statistics = dict(cached)
    else:
        statistics = build_statistics(data, queries, records, groups)
    f = Formulas(statistics)
    evaluation = Evaluation(groups, labels, ntrain)
    # Frozen configuration from the prior experiment. Only fit queries train the anchor.
    baseline = f.bm25f(2., .25, 8.)
    _, features = feature_matrix(f, baseline, groups)
    anchor = learn(features, groups, labels, split['fit'], 4, rounds=100).predict(features, num_threads=4)
    signals = uncertainty(anchor, baseline, groups, ids)
    short = [shortlists_for(anchor, groups, ids, k) for k in (15, 24)]
    calls = [np.array([len(s.get(i, ())) for i in range(ntrain)]) for s in short]
    oracle = [evaluation.per_query(oracle_scores(anchor, labels, s)) for s in short]
    report = {'queries': {'dev': len(dev), 'audit': len(audit)},
              'oracle': compare(oracle, calls, dev, audit, signals)}
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if args.weights:
        encoder = CrossEncoder(args.weights, args.device, 4)
        scores = score_shortlist(encoder, read_docs(data), queries, records, short[1], tokenize, stem, args.batch_size)
        ranks = [evaluation.per_query(rerank(anchor, scores, s, 'passage', 1.)) for s in short]
        report['neural'] = compare(ranks, calls, dev, audit, signals)
        args.report.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
