"""Compare frozen E5 and lexical reciprocal-rank fusion on fixed candidates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from solution import Data, Evaluation, Formulas, make_layout, paired_result, read_docs, split_queries


def encode(texts, tokenizer, model, device, max_length):
    import torch

    batches = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            inputs = tokenizer(texts[i:i + 64], padding=True, truncation=True,
                               max_length=max_length, return_tensors='pt').to(device)
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            batches.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
            if i and i % 4096 == 0:
                print(f'Encoded {i}/{len(texts)} texts', flush=True)
    return np.concatenate(batches)


def reciprocal_ranks(scores, groups, indices):
    result = np.zeros(len(scores))
    for i in indices:
        s, e = groups[i]
        sorted_rows = s + np.argsort(-scores[s:e], kind='stable')
        result[sorted_rows] = 1 / (20 + np.arange(1, e-s+1))
    return result


def recall(scores, groups, labels, indices, k):
    recalls = []
    for i in indices:
        s, e = groups[i]
        relevant = labels[s:e] >= 2
        if relevant.any():
            top = np.argsort(-scores[s:e], kind='stable')[:k]
            recalls.append(relevant[top].sum() / relevant.sum())
    return float(np.mean(recalls)) if recalls else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    parser.add_argument('cache', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dev-size', type=int, default=200)
    parser.add_argument('--audit-size', type=int, default=300)
    parser.add_argument('--confirm-pilot', type=Path)
    parser.add_argument('--test-submission', type=Path)
    parser.add_argument('--scores', type=Path, help='save unsupervised scores for a paired fusion test')
    args = parser.parse_args()

    if args.test_submission and not args.confirm_pilot:
        parser.error('--test-submission requires the frozen pilot configuration')

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(6)
    data = Data(args.data)
    queries, records, groups, labels, objects, object_rows, ntrain, keys = make_layout(data)
    parts, _ = split_queries(keys, ntrain)
    rng = np.random.default_rng(2306)
    dev = sorted(rng.choice(parts['dev'], args.dev_size, replace=False))
    pilot_audit = sorted(rng.choice(parts['audit'], args.audit_size, replace=False))
    pilot = None
    if args.confirm_pilot:
        pilot = json.loads(args.confirm_pilot.read_text())
        if (pilot.get('confirmation', False) or
                (pilot['dev_n'], pilot['audit_n']) != (len(dev), len(pilot_audit))):
            raise ValueError('Confirmation needs the original report and matching pilot split')
    audit = sorted(set(parts['audit']) - set(pilot_audit)) if pilot else pilot_audit
    indices = list(range(ntrain, len(groups))) if args.test_submission else sorted(dev + audit)
    rows = [row for i in indices for row in range(*groups[i])]
    wanted = {records[row][1] for row in rows}
    passages = {}
    for did, _, title, body in read_docs(data):
        if did not in wanted:
            continue
        passages[did] = 'passage: ' + ' '.join(title.split()[:32] + body.split(None, 96)[:96])
        wanted.remove(did)
        if not wanted:
            break
    if wanted:
        raise ValueError(f'Missing {len(wanted)} candidate documents')

    print(f'Extracted {len(passages)} documents for {len(indices)} queries', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModel.from_pretrained(args.weights, local_files_only=True).eval().to(args.device)
    docs = sorted(passages, key=lambda did: (len(passages[did]), did))
    document_vectors = encode([passages[did] for did in docs], tokenizer, model, args.device, 128)
    query_vectors = encode(['query: ' + ' '.join(queries[i]) for i in indices],
                           tokenizer, model, args.device, 64)
    doc_positions = {doc: i for i, doc in enumerate(docs)}
    query_positions = {query: i for i, query in enumerate(indices)}
    dense = np.zeros(len(records))
    dense[rows] = np.einsum(
        'ij,ij->i', query_vectors[[query_positions[records[row][0]] for row in rows]],
        document_vectors[[doc_positions[records[row][1]] for row in rows]],
    )
    if not np.isfinite(dense[rows]).all():
        raise ValueError('Non-finite E5 similarities')
    with np.load(args.cache) as archive:
        formulas = Formulas(dict(archive))
    bm25 = formulas.bm25f(2., .25, 8.)
    bm_ranks = reciprocal_ranks(bm25, groups, indices)
    e5_ranks = reciprocal_ranks(dense, groups, indices)
    evaluation = Evaluation(groups, labels, ntrain)

    def fuse(weight):
        return (1 - weight) * bm_ranks + weight * e5_ranks

    if args.test_submission:
        weight = float(pilot['e5_rrf_weight'])
        prediction = fuse(weight)
        scores = np.empty(len(records)-groups[ntrain][0], dtype=int)
        test_start = groups[ntrain][0]
        for left, right in groups[ntrain:]:
            order = np.argsort(-prediction[left:right], kind='stable')
            scores[left-test_start+order] = np.arange(right-left, 0, -1)
        with args.test_submission.open('w', newline='', encoding='utf-8') as out:
            writer = csv.writer(out)
            writer.writerow(('ObjectId', 'Score'))
            writer.writerows((oid, scores[object_rows[oid]-test_start]) for oid, _, _ in objects)
        report = {'test_n': len(indices), 'candidate_pairs': len(rows), 'e5_rrf_weight': weight}
        args.report.write_text(json.dumps(report, indent=2) + '\n')
        return

    weight = (float(pilot['e5_rrf_weight']) if pilot else
              max((.15, .3, .5, .7, .85), key=lambda w: evaluation.metric(fuse(w), dev)))
    report = {'dev_n': len(dev), 'audit_n': len(audit), 'candidate_pairs': len(rows),
              'unique_documents': len(docs), 'e5_rrf_weight': weight,
              'confirmation': pilot is not None, 'methods': {}}
    baseline = evaluation.per_query(bm25)[audit]
    for name, score in [('BM25F', bm25), ('E5', dense), ('BM25F + E5', fuse(weight))]:
        report['methods'][name] = {
            'dev_ndcg10': evaluation.metric(score, dev),
            'audit': paired_result(evaluation.per_query(score)[audit], baseline),
            'audit_recall10': recall(score, groups, labels, audit, 10),
            'audit_recall24': recall(score, groups, labels, audit, 24),
        }
    relative = paired_result(evaluation.per_query(fuse(weight))[audit],
                             evaluation.per_query(dense)[audit])
    relative['delta_vs_e5'] = relative.pop('delta_vs_bm25f')
    report['fusion_vs_e5'] = relative
    if args.scores:
        np.savez_compressed(args.scores, rows=rows, e5=dense[rows], bm25f=bm25[rows])
    args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
