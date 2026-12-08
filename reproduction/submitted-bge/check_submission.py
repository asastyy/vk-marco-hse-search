"""Verify Kaggle coverage, order, scores and candidate counts."""
import argparse
import csv
import math
from collections import defaultdict

from solution import Data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', help='official ZIP or unpacked directory')
    parser.add_argument('submission')
    args = parser.parse_args()
    data = Data(args.data)
    with data.open('objects.csv') as source:
        query_by_object = {int(row['ObjectId']): int(row['QueryId'])
                           for row in csv.DictReader(source)}
    with data.open('sample_submission.csv') as source:
        sample = [int(row['ObjectId']) for row in csv.DictReader(source)]
    with open(args.submission, encoding='utf-8', newline='') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ['ObjectId', 'Score']:
            raise ValueError(f'Invalid Kaggle header: {reader.fieldnames}')
        rows = [(int(row['ObjectId']), float(row['Score'])) for row in reader]
    submitted = [oid for oid, _ in rows]
    if len(submitted) != len(set(submitted)) or set(submitted) != set(query_by_object):
        raise ValueError('ObjectId coverage does not match objects.csv')
    if set(submitted) != set(sample):
        raise ValueError('ObjectId coverage does not match sample_submission.csv')
    by_query = defaultdict(list)
    for oid, score in rows:
        if not math.isfinite(score):
            raise ValueError(f'Invalid score for {oid}')
        by_query[query_by_object[oid]].append(score)
    for qid, scores in by_query.items():
        if set(scores) != set(range(1, len(scores) + 1)):
            raise ValueError(f'Ranks are not unique and contiguous for query {qid}')
    print(f'OK: {len(rows):,} objects, {len(by_query):,} queries')


if __name__ == '__main__':
    main()
