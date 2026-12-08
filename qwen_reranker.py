"""Batched yes/no scoring with the pinned Qwen3 reranker."""
class QwenReranker:
    def __init__(self, weights, device='cuda', max_length=288):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            weights, local_files_only=True, padding_side='left'
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            weights, local_files_only=True, use_safetensors=True,
            dtype=torch.float16,
        ).to(device).eval()
        self.prefix = self.tokenizer.encode(
            '<|im_start|>system\nJudge relevance using the document and query. '
            'Answer only yes or no.<|im_end|>\n<|im_start|>user\n',
            add_special_tokens=False,
        )
        self.suffix = self.tokenizer.encode(
            '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
            add_special_tokens=False,
        )
        self.yes = self.tokenizer.convert_tokens_to_ids('yes')
        self.no = self.tokenizer.convert_tokens_to_ids('no')

    def predict(self, pairs):
        prompts = [
            '<Instruct>: Find documents that directly answer the web search query.'
            f'\n<Query>: {query}\n<Document>: {document}'
            for query, document in pairs
        ]
        tokens = self.tokenizer(
            prompts, add_special_tokens=False, truncation=True,
            max_length=self.max_length - len(self.prefix) - len(self.suffix),
        )['input_ids']
        inputs = self.tokenizer.pad(
            {'input_ids': [self.prefix + item + self.suffix for item in tokens]},
            padding=True, return_attention_mask=True, return_tensors='pt', pad_to_multiple_of=8,
        ).to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
            scores = logits[:, self.yes].float() - logits[:, self.no].float()
        return scores.cpu().numpy()


class DualQwenReranker:
    """Score independent halves in parallel across two CUDA devices."""

    def __init__(self, weights):
        from concurrent.futures import ThreadPoolExecutor

        self.first = QwenReranker(weights, 'cuda:0')
        self.second = QwenReranker(weights, 'cuda:1')
        self.pool = ThreadPoolExecutor(max_workers=2)

    def predict(self, pairs):
        import numpy as np

        if len(pairs) < 2:
            return self.first.predict(pairs)
        split = len(pairs) // 2
        first = self.pool.submit(self.first.predict, pairs[:split])
        second = self.pool.submit(self.second.predict, pairs[split:])
        return np.concatenate((first.result(), second.result()))
