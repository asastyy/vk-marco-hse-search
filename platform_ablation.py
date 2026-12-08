"""Offline audit of a domain-match bonus for explicit platform mentions."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from solution import Data, Evaluation, Formulas, cache_signature, feature_matrix, learn, make_layout, paired_result, split_queries

ALIASES = {
    'youtube': ('youtube.com', 'youtu.be'), 'yutube': ('youtube.com', 'youtu.be'),
    'ютуб': ('youtube.com', 'youtu.be'), 'ютубе': ('youtube.com', 'youtu.be'),
    'rutube': ('rutube.ru',), 'рутуб': ('rutube.ru',), 'рутубе': ('rutube.ru',),
    'вконтакте': ('vk.com', 'vk.ru'), 'вк': ('vk.com', 'vk.ru'),
    'telegram': ('t.me', 'telegram.org'), 'телеграм': ('t.me', 'telegram.org'),
    'авито': ('avito.ru',), 'avito': ('avito.ru',), 'госуслуги': ('gosuslugi.ru',),
    'wildberries': ('wildberries.ru',), 'ozon': ('ozon.ru',), 'озон': ('ozon.ru',),
    'tiktok': ('tiktok.com',), 'тикток': ('tiktok.com',), 'дзен': ('dzen.ru',),
    'википедия': ('wikipedia.org',), 'wikipedia': ('wikipedia.org',),
}


def host_matches(url, domains):
    try:
        host = urlsplit(url if '://' in url else '//' + url).hostname or ''
    except ValueError:
        return False
    host = host.lower().rstrip('.')
    return any(host == domain or host.endswith('.' + domain) for domain in domains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    data = Data(args.data)
    queries, records, groups, labels, _, _, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    with np.load(args.cache / (cache_signature(data) + '.npz')) as cache:
        f = Formulas(dict(cache))
    baseline = f.bm25f(2., .25, 8.)
    _, features = feature_matrix(f, baseline, groups)
    anchor = learn(features, groups, labels, parts['fit'], 4, rounds=100).predict(features, num_threads=4)
    evaluation = Evaluation(groups, labels, ntrain)
    platform = {}
    dids = set()
    for qi in parts['dev'] + parts['audit']:
        domains = {domain for term in keys[qi].split() for domain in ALIASES.get(term, ())}
        if domains:
            platform[qi] = domains
            dids.update(records[i][1] for i in range(*groups[qi]))
    matches = {}
    with data.open('vkmarco-docs.tsv') as source:
        for line in source:
            did, _, text = line.partition('\t')
            if did in dids:
                matches[did] = text.partition('\t')[0].strip()
                if len(matches) == len(dids):
                    break
    if len(matches) != len(dids):
        raise ValueError('Some candidate URLs were not found')
    bonus = np.zeros(len(records))
    for qi, domains in platform.items():
        for row in range(*groups[qi]):
            bonus[row] = host_matches(matches[records[row][1]], domains)
    norm = evaluation.normalize(anchor)
    dev = [q for q in parts['dev'] if q in platform]
    audit = [q for q in parts['audit'] if q in platform]
    if not dev or not audit:
        raise ValueError('No eligible queries in dev or audit')
    grid = (0., .05, .1, .2, .4, .8)
    weight = max(grid, key=lambda w: evaluation.metric(norm + w * bonus, dev))
    scores = evaluation.per_query(norm + weight * bonus)
    base = evaluation.per_query(norm)
    report = {
        'weight': weight, 'dev_queries': len(dev), 'audit_queries': len(audit),
        'dev_grid': {str(w): evaluation.metric(norm + w * bonus, dev) for w in grid},
        'baseline_slice': float(base[audit].mean()),
        'baseline_all': float(base[parts['audit']].mean()),
    }
    for name, idx in (('platform_slice', audit), ('all_audit', parts['audit'])):
        row = paired_result(scores[idx], base[idx])
        row['delta_vs_lambdarank'] = row.pop('delta_vs_bm25f')
        report[name] = row
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
