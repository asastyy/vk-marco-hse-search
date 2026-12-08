"""Compare frozen multilingual rerankers on identical top-24 candidates."""
import argparse
import json
from pathlib import Path

import numpy as np

from neural import CrossEncoder, rerank, score_shortlist, shortlists_for
from solution import (
    Data, Evaluation, Formulas, build_statistics, feature_matrix, learn, make_layout,
    paired_result, read_docs, split_queries, stem, tokenize,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--minilm', type=Path, required=True)
    parser.add_argument('--bge', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    mini = CrossEncoder(args.minilm, args.device, 4)
    bge = CrossEncoder(args.bge, args.device, 4)
    if args.device == 'cuda':
        # Half precision for BGE; MiniLM is the previous float32 reference.
        bge.model.half()
        if bge.torch.cuda.device_count() >= 2:
            bge.device = 'cuda:1'
            bge.model.to(bge.device)
    for name, encoder in (('MiniLM', mini), ('BGE', bge)):
        score = encoder.predict([('что такое панда', 'панда — медведь')])
        if not np.isfinite(score).all():
            raise ValueError(f'{name} preflight returned non-finite scores')
        print(f'{name} preflight passed on {encoder.device}', flush=True)
    data = Data(args.data)
    queries, records, groups, labels, _, _, ntrain, keys = make_layout(data)
    splits, _ = split_queries(keys, ntrain)
    fit, dev, audit = (splits[name] for name in ('fit', 'dev', 'audit'))
    f = Formulas(build_statistics(data, queries, records, groups))
    _, features = feature_matrix(f, f.bm25f(2., .25, 8.), groups)
    anchor = learn(features, groups, labels, fit, 4, rounds=100).predict(features, num_threads=4)
    shortlist = shortlists_for(anchor, groups, dev + audit, 24)
    vocabulary = sorted({stem(term) for q in queries for term in q})
    weights = dict(zip(vocabulary, np.log1p((float(f.a['N']) - f.a['df'] + .5) /
                                            (f.a['df'] + .5)), strict=True))
    del features
    scored_mini, scored_bge = score_shortlist(
        [mini, bge], read_docs(data), queries, records, shortlist, tokenize, stem,
        args.batch_size, passage_weights=weights,
    )
    evaluation = Evaluation(groups, labels, ntrain)
    reference = rerank(anchor, scored_mini, shortlist, 'weighted', 1.)
    alternative = rerank(anchor, scored_bge, shortlist, 'weighted', 1.)
    weighted = {w: (1 - w) * reference + w * alternative for w in (0., .25, .5, .75, 1.)}
    dev_results = {w: evaluation.metric(scores, dev) for w, scores in weighted.items()}
    chosen = max(dev_results, key=dev_results.get)
    base_audit = evaluation.per_query(reference)[audit]
    results = {}
    for weight in sorted({0., 1., chosen}):
        audit_result = paired_result(evaluation.per_query(weighted[weight])[audit], base_audit)
        audit_result['delta_vs_minilm'] = audit_result.pop('delta_vs_bm25f')
        results[str(weight)] = audit_result
    report = {
        'dev_queries': len(dev), 'audit_queries': len(audit),
        'bge_weight_selected_on_dev': chosen, 'dev': dev_results, 'audit': results,
        'shortlist_depth': 24, 'passage': 'Weighted passage 50/50',
    }
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
