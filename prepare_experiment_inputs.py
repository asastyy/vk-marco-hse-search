"""Recreate the derived arrays consumed by the BGE fusion notebooks."""
import argparse
from pathlib import Path

import numpy as np

from solution import Data, make_layout, split_queries, stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    parser.add_argument('statistics', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dense-scores', type=Path)
    args = parser.parse_args()
    queries, records, groups, _, _, _, ntrain, keys = make_layout(Data(args.data))
    vocabulary = sorted({stem(term) for query in queries for term in query})
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.statistics) as stats:
        df = stats['df']
        idf = np.log1p((float(stats['N']) - df + .5) / (df + .5))
    if len(vocabulary) != len(idf):
        raise ValueError('Statistics and dataset have different vocabulary sizes')
    np.savez_compressed(args.output/'idf.npz', terms=vocabulary, idf=idf)
    if args.dense_scores is None:
        return
    parts, _ = split_queries(keys, ntrain)
    rng = np.random.default_rng(2306)
    dev = sorted(rng.choice(parts['dev'], 200, replace=False))
    old_audit = rng.choice(parts['audit'], 300, replace=False)
    audit = sorted(rng.choice(sorted(set(parts['audit']) - set(old_audit)), 400, replace=False))
    indices = sorted(dev + audit)
    rows = [row for i in indices for row in range(*groups[i])]
    with np.load(args.dense_scores) as scores:
        available = scores['rows']
        positions = np.searchsorted(available, rows)
        if np.any(positions >= len(available)) or not np.array_equal(available[positions], rows):
            raise ValueError('Dense scores do not cover the selected validation queries')
        np.savez_compressed(args.output/'signals.npz', dev=dev, audit=audit, rows=rows,
                            keys=[keys[i] for i in indices], docs=[records[row][1] for row in rows],
                            e5=scores['e5'][positions], bm25f=scores['bm25f'][positions])


if __name__ == '__main__':
    main()
