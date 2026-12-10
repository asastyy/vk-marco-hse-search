import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from adaptive_depth import oracle_scores, uncertainty
from neural import shortlists_for
from solution import Data, Evaluation, Formulas, cache_signature, feature_matrix, learn, make_layout, split_queries

parser = argparse.ArgumentParser(description='Test a learned adaptive-depth selector on oracle gain.')
parser.add_argument('archive', type=Path)
parser.add_argument('--cache', required=True, type=Path)
parser.add_argument('--report', required=True, type=Path)
args = parser.parse_args()
archive = args.archive
data = Data(archive)
queries, records, groups, labels, _, _, ntrain, keys = make_layout(data)
parts, _ = split_queries(keys, ntrain)
with np.load(args.cache / (cache_signature(data) + '.npz')) as cached:
    formulas = Formulas(dict(cached))
baseline = formulas.bm25f(2., .25, 8.)
_, local = feature_matrix(formulas, baseline, groups)
evaluation = Evaluation(groups, labels, ntrain)
fit, dev, audit = (np.array(parts[name]) for name in ('fit', 'dev', 'audit'))
rng = np.random.default_rng(36)
folds = np.array_split(rng.permutation(fit), 3)
def predict(ids):
    import lightgbm as lgb
    pairs = np.concatenate([np.arange(*groups[q]) for q in sorted(ids)])
    group = [groups[q][1] - groups[q][0] for q in sorted(ids)]
    samples = lgb.Dataset(local[pairs], label=labels[pairs], group=group)
    params = dict(objective='lambdarank', metric='ndcg', label_gain=[0, 1, 3, 7],
        lambdarank_truncation_level=13, learning_rate=.05, num_leaves=31,
        min_child_samples=80, feature_fraction=.9, lambda_l2=2., seed=42,
        deterministic=True, force_col_wise=True, num_threads=4, verbosity=-1)
    model = lgb.train(params, samples, num_boost_round=100)
    return model.predict(local, num_threads=4)

def rows(scores, query_ids):
    signal = uncertainty(scores, baseline, groups, query_ids)
    short = [shortlists_for(scores, groups, query_ids, k) for k in (15, 24)]
    oracle = np.column_stack([evaluation.per_query(oracle_scores(scores, labels, s))[query_ids] for s in short])
    extra = np.array([len(short[1][q])-len(short[0][q]) for q in query_ids])
    profiles = []
    for q in query_ids:
        a,b=groups[q]
        candidate_scores = np.sort(scores[a:b])[::-1]
        scale = max(np.ptp(candidate_scores), 1e-12)
        profiles.append([len(queries[q]), b-a, int(bool(re.search('[a-z]', keys[q]))),
           int(bool(re.search('[әғқңөұүһі]',keys[q]))),
           *(values.get(q, np.nan) for values in signal.values()),
           np.std(candidate_scores)/scale,
           (candidate_scores[0]-candidate_scores[min(9,b-a-1)])/scale,
           (candidate_scores[min(9,b-a-1)]-candidate_scores[min(14,b-a-1)])/scale,
           baseline[a:b].max(), np.mean(local[a:b,0])])
    return np.array(profiles), oracle, extra

oof = [rows(predict(np.concatenate([folds[j] for j in range(3) if i!=j])), hold)
       for i,hold in enumerate(folds)]
train_x, train_y, train_cost = map(np.concatenate, zip(*oof))
target = (train_y[:,1]-train_y[:,0]) / np.maximum(train_cost, 1)
eligible = train_cost>0
gate = HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=9,l2_regularization=1.,
                                    min_samples_leaf=150, random_state=36).fit(
                                        train_x[eligible],target[eligible],sample_weight=train_cost[eligible])
pred = predict(fit)
np.testing.assert_allclose(evaluation.metric(pred,audit), .6026354200722847, atol=1e-8)
dx, dy, dc = rows(pred,dev)
ax, ay, ac = rows(pred,audit)
ds, ass = gate.predict(dx), gate.predict(ax)
budget = .25 * sum(min(15,groups[q][1]-groups[q][0]) for q in dev)
choices = []
for pct in (50,55,60,65,70,75,80,85,90,95):
    threshold = np.percentile(ds[dc>0],pct)
    keep = (ds>=threshold)&(dc>0)
    if dc[keep].sum() <= budget:
        choices.append((float(np.where(keep,dy[:,1],dy[:,0]).mean()),float(threshold)))
val, threshold = max(choices)
keep = (ass>=threshold)&(ac>0)
cost = int(ac[keep].sum())
random = (ay[:,0]+cost/ac.sum()*(ay[:,1]-ay[:,0])).mean()
gain = ay[:, 1] - ay[:, 0]
boot = []
for _ in range(3000):
    sample = rng.integers(len(audit), size=len(audit))
    rate = float((ac[sample] * keep[sample]).sum() / max(ac[sample].sum(), 1))
    boot.append(float((gain[sample] * (keep[sample] - rate)).mean()))
result = dict(ci95_vs_random=np.quantile(boot, [.025, .975]).tolist(),
              dev=val, audit=float(np.where(keep,ay[:,1],ay[:,0]).mean()),
              random_same_cost=float(random), added_candidates=cost, expanded=int(keep.sum()))
out = args.report
out.write_text(json.dumps(result,indent=2)+'\n')
print(out.read_text())
