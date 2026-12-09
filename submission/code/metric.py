"""Course validation metric, isolated from the generator."""

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


class ValidationMetric:
    def __init__(self, path, device):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(path, local_files_only=True).eval().to(device)
        )
        self.device = device

    @torch.inference_mode()
    def encode(self, texts):
        batches = []
        for i in range(0, len(texts), 128):
            inputs = self.tokenizer(
                texts[i : i + 128],
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1).to(hidden.dtype)
            batches.append(
                F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9))
            )
        embeddings = torch.cat(batches)
        assert embeddings.shape[1] == 384
        return embeddings
