"""Optional cross-encoder cascade with a paired lead/passage ablation."""
from collections import defaultdict

import numpy as np


class CrossEncoder:
    def __init__(self, weights, device, threads):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else (
                'mps' if torch.backends.mps.is_available() else 'cpu')
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            weights, local_files_only=True, use_safetensors=True,
        ).to(device).eval()

    def predict(self, pairs):
        queries, passages = zip(*pairs)
        inputs = self.tokenizer(
            list(queries), list(passages), padding=True, truncation=True,
            max_length=224, return_tensors='pt',
        ).to(self.device)
        with self.torch.inference_mode():
            scores = self.model(**inputs).logits
        return scores.float().cpu().numpy().reshape(-1)


def select_passage(words, stems, query):
    """Choose 96 words with maximum query coverage; prefer an earlier tie."""
    start = max(range(0, len(words), 48), default=0, key=lambda i:
                len(query.intersection(stems[i:i + 96])))
    return ' '.join(words[start:start + 96])


def weighted_passage_start(stems, query, weights):
    """Reward rare terms, exact numbers and ordered query bigrams."""
    wanted = set(query)
    phrases = set(zip(query, query[1:]))

    def score(start):
        window = stems[start:start + 96]
        terms = wanted.intersection(window)
        exact = phrases.intersection(zip(window, window[1:]))
        return sum(weights.get(term, 1.) * (1.5 if any(c.isdigit() for c in term) else 1.)
                   for term in sorted(terms)) + sum(
                       .5 * min(weights.get(a, 1.), weights.get(b, 1.))
                       for a, b in sorted(exact)
                   )

    return max(range(0, len(stems), 48), default=0, key=score)


def weighted_passage(words, stems, query, weights):
    start = weighted_passage_start(stems, query, weights)
    return ' '.join(words[start:start + 96])


def score_shortlist(encoder, documents, queries, records, shortlists, tokenize, stem, batch_size,
                    passage_weights=None, include_plain=True):
    by_document = defaultdict(list)
    multiple = isinstance(encoder, list)
    encoders = encoder if multiple else [encoder]
    outputs = [np.full((len(records), 3 if passage_weights is not None else 2),
                       np.nan, dtype=np.float32) for _ in encoders]
    for rows in shortlists.values():
        for row in rows:
            _, did = records[row]
            by_document[did].append(row)
    pairs, destinations = [], []
    qstems = [list(map(stem, q)) for q in queries]
    qsets = [set(q) for q in qstems]
    qtext = [' '.join(q[:64]) for q in queries]
    completed = 0

    def flush():
        nonlocal completed
        if pairs:
            for model, output in zip(encoders, outputs, strict=True):
                values = model.predict(pairs)
                if not np.isfinite(values).all():
                    raise ValueError('Non-finite cross-encoder scores')
                for (row, column), value in zip(destinations, values, strict=True):
                    output[row, list(column)] = value
            completed += len(pairs)
            if completed // 4096 != (completed - len(pairs)) // 4096:
                print(f'Cross-encoder evaluated {completed} pairs', flush=True)
            pairs.clear()
            destinations.clear()

    for did, _, title, body in documents:
        if did not in by_document:
            continue
        words = tokenize(body)
        stems = [stem(w) for w in words]
        heading = ' '.join(title.split()[:48])
        lead = ' '.join(words[:96])
        for row in by_document.pop(did):
            qi, _ = records[row]
            passages = [(0, lead)]
            if include_plain:
                passages.append((1, select_passage(words, stems, qsets[qi])))
            if passage_weights is not None:
                passages.append((2, weighted_passage(words, stems, qstems[qi], passage_weights)))
            columns_by_text = defaultdict(list)
            for column, text in passages:
                columns_by_text[text].append(column)
            for text, columns in columns_by_text.items():
                pairs.append((qtext[qi], f'{heading}\n{text}'))
                destinations.append((row, columns))
                if len(pairs) >= batch_size:
                    flush()
        if not by_document:
            break
    flush()
    if by_document:
        raise ValueError(f'Missing {len(by_document)} neural shortlist documents')
    return outputs if multiple else outputs[0]


def shortlists_for(scores, groups, query_indices, depth):
    return {
        i: left + np.argsort(-scores[left:right], kind='stable')[:depth]
        for i in query_indices
        for left, right in [groups[i]]
    }


def rerank(scores, neural, shortlists, variant, weight, passage_share=.5):
    result = scores.copy()
    for rows in shortlists.values():
        lexical_rank = np.arange(len(rows), 0, -1)
        logits = neural[rows, 0]
        if variant in ('passage', 'weighted'):
            column = 1 if variant == 'passage' else 2
            logits = (1. - passage_share) * logits + passage_share * neural[rows, column]
        neural_order = np.argsort(-logits, kind='stable')
        neural_rank = np.empty_like(lexical_rank)
        neural_rank[neural_order] = lexical_rank
        order = np.argsort(-((1 - weight) * lexical_rank + weight * neural_rank), kind='stable')
        # Keep the shortlist above its tail and encode ties explicitly.
        result[rows[order]] = np.max(scores[rows]) + np.arange(len(rows), 0, -1)
    return result
