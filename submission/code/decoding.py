"""Batched beam search and optional reranking with training-caption word statistics."""

import torch
from torch.nn import functional as F
from caption import BOS, EOS, PAD, UNK, Captioner


def restore_heads(specs, device):
    heads = []
    for spec in specs:
        if "retrieval" in spec:
            from retrieval import RetrievalEditor

            head = RetrievalEditor(**spec["config"])
            head.set_memory(spec["retrieval"], device)
        elif spec.get("editor"):
            from editor import Editor

            head = Editor(**spec["config"])
        else:
            head = Captioner(**spec["config"])
        from compact import expand_state

        head.load_state_dict(expand_state(spec["head"]))
        heads.append(head.eval().to(device))
    return heads


def words_vector(seq, idf):
    output = torch.zeros(*seq.shape[:-1], len(idf), device=seq.device)
    return F.normalize(output.scatter_(-1, seq, 1.0) * idf, dim=-1)


def corpus_bank(captions, vocab):
    from caption import training_text

    other, ids, _ = training_text(captions)
    if other != vocab:
        raise ValueError("Training vocabulary differs from checkpoint.")
    return torch.unique(ids, dim=0)


def expand_memory(memory, count):
    return memory[:, None].expand(-1, count, -1, -1).flatten(0, 1)


def pad_to(seq, width):
    return F.pad(seq, (0, width - seq.shape[-1]), value=PAD)


def decode_batch(
    heads,
    features,
    bank,
    bank_vectors,
    idf,
    beam,
    max_words,
    modes,
    verifier=None,
    verifier_x=None,
    bank_text=None,
    offset=0,
    extra=None,
):
    memories = [m.visual(x) for m, x in zip(heads, features)]
    lexical = F.normalize(
        torch.stack(
            [F.normalize(m.word_scores(v).float()) for m, v in zip(heads, memories)]
        ).mean(0)
    )
    n = len(lexical)
    nbest = 8
    candidate_seq = bank[(lexical @ bank_vectors.T).topk(nbest).indices]
    outputs = {"retrieval": candidate_seq[:, 0]}
    memories = [
        h.condition(m, h.neighbors(x, 7)) if hasattr(h, "neighbors") else m
        for h, m, x in zip(heads, memories, features)
    ]
    if any(hasattr(h, "condition") and not hasattr(h, "neighbors") for h in heads):
        from risk import sample
        import numpy as np

        first = [
            (h, m)
            for h, m in zip(heads, memories)
            if not hasattr(h, "condition") or hasattr(h, "neighbors")
        ]
        if not first:
            raise ValueError("The editor requires a first-pass captioner")
        uniforms = np.stack(
            [
                np.random.default_rng(17281 + t).random((5, 22), dtype=np.float32)
                for t in range(offset, offset + n)
            ]
        )
        drafts = sample(
            [h for h, m in first],
            [m for h, m in first],
            torch.from_numpy(uniforms).to(idf.device),
            5,
            22,
        )
        drafts = torch.cat([pad_to(drafts, bank.size(1)), candidate_seq[:, :2]], 1)
        memories = [
            h.condition(m, drafts)
            if hasattr(h, "condition") and not hasattr(h, "neighbors")
            else m
            for h, m in zip(heads, memories)
        ]
    sequence = torch.full((n, 1, 1), BOS, device=idf.device, dtype=torch.long)
    raw = torch.zeros(n, 1, device=idf.device)
    lens = torch.zeros_like(raw)
    finished = torch.zeros_like(raw, dtype=torch.bool)
    memory_k = memories
    for step in range(max_words):
        k = sequence.shape[1]
        if step == 1:
            memory_k = [expand_memory(v, k) for v in memories]
        prefix = sequence.flatten(0, 1)
        logs = (
            torch.stack(
                [
                    m.language(v, prefix)[:, -1].float().log_softmax(-1)
                    for m, v in zip(heads, memory_k)
                ]
            )
            .mean(0)
            .reshape(n, k, -1)
        )
        logs[:, :, [PAD, BOS, UNK]] = -torch.inf
        if step < 3:
            logs[:, :, EOS] = -torch.inf
        if step == max_words - 1:
            last = logs[:, :, EOS].clone()
            logs.fill_(-torch.inf)
            logs[:, :, EOS] = last
        logs = logs.masked_fill(finished[:, :, None], -torch.inf)
        logs[:, :, PAD] = torch.where(finished, 0.0, logs[:, :, PAD])
        lengths = lens + (~finished).float()
        scores = raw[:, :, None] + logs
        norm = scores / lengths[:, :, None].clamp_min(1).pow(0.85)
        flat_ix = norm.flatten(1).topk(beam).indices
        parent, token = flat_ix // len(idf), flat_ix % len(idf)
        sequence = torch.cat(
            [
                sequence.gather(
                    1, parent[:, :, None].expand(-1, -1, sequence.shape[-1])
                ),
                token[:, :, None],
            ],
            2,
        )
        raw = scores.flatten(1).gather(1, flat_ix)
        lens = lengths.gather(1, parent)
        finished = finished.gather(1, parent) | (token == EOS)
        if finished.all():
            break
    outputs["beam"] = sequence[:, 0]
    if any(name.startswith("hybrid") for name in modes):
        # Compare fluent beam candidates to captions of the training corpus using
        # the same image-conditioned per-token likelihood and lexical objective.
        candidates = candidate_seq.flatten(0, 1)
        length = int((candidates != PAD).sum(1).max())
        candidates = candidates[:, :length]
        next_ids = candidates[:, 1:]
        total = torch.stack(
            [
                m.language(expand_memory(v, nbest), candidates[:, :-1])
                .float()
                .log_softmax(-1)
                .gather(-1, next_ids[:, :, None])
                .squeeze(-1)
                for m, v in zip(heads, memories)
            ]
        ).mean(0)
        total = (total * (next_ids != PAD)).sum(1).reshape(n, nbest)
        used = (next_ids != PAD).sum(1).reshape(n, nbest)
        width = max(length, sequence.shape[-1])
        both = torch.cat(
            [pad_to(sequence, width), pad_to(candidates.reshape(n, nbest, -1), width)],
            1,
        )
        language = torch.cat([raw / lens.clamp_min(1), total / used.clamp_min(1)], 1)
        match = (words_vector(both, idf) * lexical[:, None]).sum(-1)
        for name in modes:
            if name.startswith("hybrid"):
                weight = float(name[6:])
                winner = (language + weight * match).argmax(1)
                outputs[name] = both[torch.arange(n, device=idf.device), winner]
    if any(name.startswith("risk") for name in modes):
        from risk import risk_choices

        outputs.update(
            risk_choices(
                heads,
                memories,
                lexical,
                idf,
                sequence,
                candidate_seq,
                bank,
                verifier,
                verifier_x,
                bank_text,
                modes,
                offset,
                extra,
                extra.get("samples", 40) if extra else 40,
            )
        )
    return {name: outputs[name].cpu().tolist() for name in modes}


@torch.inference_mode()
def captions_from_features(
    heads,
    caches,
    bank,
    vocab,
    idf,
    device,
    modes,
    batch=48,
    beam=5,
    verifier=None,
    verifier_cache=None,
    extra=None,
):
    bank = bank.to(device)
    idf = idf.to(device)
    vectors = words_vector(bank, idf)
    bank_text = None
    if verifier is not None:
        bank_text = torch.cat([verifier.encode_text(seq)[0] for seq in bank.split(384)])
    result = {name: [] for name in modes}
    for i in range(0, len(caches[0]), batch):
        xs = [x[i : i + batch].to(device) for x in caches]
        # FP32 decoder scoring gives the same numerical convention on ordinary CPUs.
        vx = verifier_cache[i : i + batch].to(device) if verifier is not None else None
        extra_batch = None
        if extra:
            extra_batch = dict(extra, vocab=vocab)
            for key in (
                "verifiers",
                "graders",
                "concepts",
                "roles",
                "phrases",
                "denoisers",
                "kernels",
                "neighbors",
                "judges",
                "styles",
                "preferences",
            ):
                extra_batch[key] = [
                    (m, x[i : i + batch].to(device)) for m, x in extra.get(key, [])
                ]
        seqs = decode_batch(
            heads,
            xs,
            bank,
            vectors,
            idf,
            beam,
            22,
            modes,
            verifier,
            vx,
            bank_text,
            i,
            extra_batch,
        )
        for mode, rows in seqs.items():
            for row in rows:
                words = [vocab[t] for t in row if t > UNK]
                result[mode].append(" ".join(words) + ".")
    return result
