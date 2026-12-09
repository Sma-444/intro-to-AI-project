"""Consensus scoring with descriptions sampled from the model itself."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from caption import BOS, EOS, PAD, UNK

# Coefficients on per-token log likelihood, predicted lexical match, sample word
# consensus, learned text consensus and cross-modal verification, respectively.
PROFILES = {
    "risk0": (1, 1, 0, 0, 0),
    "risk1": (0.5, 1, 2, 0, 0),
    "risk2": (0.5, 1, 1, 1, 0.4),
    "risk3": (0.3, 1, 1, 2, 0.8),
    "risk4": (0.5, 1, 1, 2, 0),
    "risk5": (0.5, 1, 1, 0, 1),
    "risk6": (0.4, 0.5, 1, 3, 0.3),
    "risk7": (0.8, 1.5, 1, 1, 0.3),
    "risk8": (0.25, 0.5, 2, 2, 0.4),
    "risk9": (0.45, 1, 1, 0, 1, 1),
    "risk10": (0.35, 0.7, 1, 0, 1.5, 2),
    "risk11": (0.35, 0.7, 1, 0, 2, 0),
    "risk12": (0.35, 0.7, 1, 0, 0, 2.5),
    "risk13": (0.25, 0.5, 0.7, 0, 2, 3),
    "risk14": (0.2, 0.5, 1, 0.5, 3, 1.5),
    "risk15": (0.45, 1, 1, 0, 1, 1, 1.5),
    "risk16": (0.45, 0.5, 1, 0, 1, 1, 3),
    "risk17": (0.60, 0.5, 0.8, 0, 0.8, 1.3, 2),
    "risk18": (0.7, 1, 0.7, 0, 0.6, 0.8, 1.4),
    "risk19": (0.4, 0.5, 0.5, 0, 1, 1, 5),
    "risk20": (0.65, 0.8, 0.8, 0.4, 0.85, 0.7, 2),
    "risk21": (0.45, 0.5, 1, 0, 1, 1, 3, 0.2),
    "risk22": (0.45, 0.5, 1, 0, 1, 1, 3, 0.5),
    "risk23": (0.55, 0.7, 0.8, 0.2, 0.85, 1, 2.5, 0.4),
    "risk24": (0.65, 0.7, 0.8, 0.2, 0.8, 0.75, 2.5, 0.8),
    "risk25": (0.55, 0.5, 1, 0, 1.1, 1.2, 2.5, 0.8),
    "risk26": (0.55, 0.5, 1, 0, 1.1, 1.2, 2.5, 1.4),
    "risk27": (0.45, 0.5, 1, 0, 1, 1, 3, 0.4),
    "risk28": (0.55, 0.7, 0.8, 0.2, 0.85, 1, 2.5, 0.2),
    "risk29": (0.55, 0.7, 0.8, 0.2, 0.85, 1, 2.5, 0),
    "risk30": (0.45, 0.5, 1, 0, 1, 1, 3, 0.5, 1, 0.35),
    "risk31": (0.5, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 1, 0.9),
    "risk32": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 2, 0.5),
    "risk33": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 0, 1.4),
    "risk34": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 2, 1.4),
    "risk35": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 3, 0),
    "risk36": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 0, 1.4, 1),
    "risk37": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 0, 1.4, 2.5),
    "risk38": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 0, 1.4, 5),
    "risk39": (0.50, 0.5, 0.8, 0.2, 0.8, 0.8, 2, 0.5, 0, 0.6, 4),
    "risk40": (0.65, 0.5, 0.8, 0.2, 0.75, 0.75, 2, 0.5, 0, 1, 7),
    **{
        f"risk{i}": (0.50, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 0, 1.15, 0)
        for i in range(41, 49)
    },
    **{
        f"risk{i}": (0.55, 0.5, 0.8, 0.2, 0.85, 0.8, 2.5, 0.5, 0, 1.4, 0)
        for i in range(49, 145)
    },
}


def repeated(x, count):
    return x[:, None].expand(-1, count, -1, -1).flatten(0, 1)


def sample(
    heads, memories, uniform, count, limit, guide=None, mixture=False, temperature=0.95
):
    n = memories[0].size(0)
    device = memories[0].device
    seq = torch.full((n * count, 1), BOS, device=device, dtype=torch.long)
    done = torch.zeros(n * count, device=device, dtype=torch.bool)
    memory = [repeated(v, count) for v in memories]
    for t in range(limit):
        experts = torch.stack(
            [
                m.language(v, seq)[:, -1].float().log_softmax(-1)
                for m, v in zip(heads, memory)
            ]
        )
        logs = (
            experts.logsumexp(0) - math.log(len(experts))
            if mixture
            else experts.mean(0)
        )
        if guide is not None:
            bias = guide.repeat_interleave(count, 0).clone()
            bias.scatter_(1, seq, 0.0)
            logs = logs + 3.2 * bias
            if seq.size(1) >= 3:
                # A duplicate trigram adds length without identifying a new attribute.
                hist = seq.unfold(1, 3, 1)
                repeat = (hist[:, :, :2] == seq[:, -2:].unsqueeze(1)).all(-1)
                penalty = torch.zeros_like(logs).scatter_add_(
                    1, hist[:, :, 2], repeat.float() * 4
                )
                logs = logs - penalty
        logs[:, [PAD, BOS, UNK]] = -torch.inf
        if t < 3:
            logs[:, EOS] = -torch.inf
        if t + 1 == limit:
            next_id = torch.full_like(done, EOS, dtype=torch.long)
        else:
            cdf = (logs / temperature).softmax(-1).cumsum(-1)
            cdf[:, -1] = 1.0
            next_id = torch.searchsorted(
                cdf, uniform[:, :, t].reshape(-1, 1).contiguous()
            ).flatten()
        next_id = next_id.masked_fill(done, PAD)
        seq = torch.cat([seq, next_id[:, None]], 1)
        done = done | (next_id == EOS)
        if done.all():
            break
    return seq.reshape(n, count, -1)


def risk_choices(
    heads,
    memories,
    lexical,
    idf,
    beam,
    nearest,
    bank,
    verifier,
    verifier_x,
    bank_text,
    names,
    offset,
    extra=None,
    count=40,
):
    from decoding import words_vector

    n = beam.shape[0]
    rng = [
        np.random.default_rng(38123 + i).random((count, 22), dtype=np.float32)
        for i in range(offset, offset + n)
    ]
    uniform = torch.from_numpy(np.stack(rng)).to(beam.device)
    if extra and extra.get("diverse", False) and len(heads) > 1:
        chunk = count // (2 * len(heads))
        temps = extra.get("temperatures", [0.95, 0.95, 0.95])
        groups = [
            sample(
                [h],
                [v],
                uniform[:, i * chunk : (i + 1) * chunk],
                chunk,
                22,
                temperature=temps[0],
            )
            for i, (h, v) in enumerate(zip(heads, memories))
        ]
        start = len(heads) * chunk
        if extra.get("guided", False):
            pivot = (start + count) // 2
            groups.append(
                sample(
                    heads,
                    memories,
                    uniform[:, start:pivot],
                    pivot - start,
                    22,
                    mixture=extra.get("mixture", False),
                    temperature=temps[1],
                )
            )
            groups.append(
                sample(
                    heads,
                    memories,
                    uniform[:, pivot:],
                    count - pivot,
                    22,
                    lexical.clamp_min(0),
                    mixture=extra.get("mixture", False),
                    temperature=temps[2],
                )
            )
        else:
            groups.append(
                sample(heads, memories, uniform[:, start:], count - start, 22)
            )
        width = max(s.size(-1) for s in groups)
        sampled = torch.cat([F.pad(s, (0, width - s.size(-1))) for s in groups], 1)
    else:
        sampled = sample(heads, memories, uniform, count, 22)
    v, _ = verifier.encode_image(verifier_x)
    nearest_text = bank[(v @ bank_text.T).topk(8).indices]
    width = max(beam.size(-1), nearest.size(-1), sampled.size(-1))
    candidates = torch.cat(
        [
            F.pad(x, (0, width - x.size(-1)))
            for x in (sampled, beam, nearest, nearest_text)
        ],
        1,
    )
    near_context = None
    if extra and extra.get("neighbors"):
        affinity = torch.stack([m.similarity(x) for m, x in extra["neighbors"]]).mean(0)
        vals, indices = affinity.topk(60)
        bank_ids = extra["neighbors"][0][0].index[indices]
        source = bank[bank_ids]
        width = max(candidates.size(-1), source.size(-1))
        candidates = torch.cat(
            [
                F.pad(candidates, (0, width - candidates.size(-1))),
                F.pad(source[:, :12], (0, width - source.size(-1))),
            ],
            1,
        )
        near_context = (vals, source, bank_text[bank_ids])
    candidates = candidates[:, :, : int((candidates != PAD).sum(-1).max())]

    def evidence(options, centers=None):
        likelihood = []
        lex = []
        semantics = []
        verify = []
        grades = []
        concepts = []
        roles = []
        phrases = []
        clean = []
        kernels = []
        token_mixture = []
        sentence_mixture = []
        for seq in options.split(8, dim=1):
            k = seq.shape[1]
            flat = seq.flatten(0, 1)
            target = flat[:, 1:]
            ll = torch.stack(
                [
                    h.language(repeated(m, k), flat[:, :-1])
                    .float()
                    .log_softmax(-1)
                    .gather(-1, target[:, :, None])
                    .squeeze(-1)
                    for h, m in zip(heads, memories)
                ]
            )
            length = (target != PAD).sum(1)
            token_mixture.append(
                (
                    ((ll.logsumexp(0) - math.log(len(heads))) * (target != PAD)).sum(1)
                    / length
                ).reshape(n, k)
            )
            joint = (ll * (target != PAD)[None]).sum(-1)
            sentence_mixture.append(
                ((joint.logsumexp(0) - math.log(len(heads))) / length).reshape(n, k)
            )
            ll = ll.mean(0)
            likelihood.append(
                ((ll * (target != PAD)).sum(1) / (target != PAD).sum(1)).reshape(n, k)
            )
            lex.append(words_vector(seq, idf))
            semantics.append(verifier.encode_text(flat)[0].reshape(n, k, -1))
            checks = [verifier.score(verifier_x, seq)]
            if extra:
                checks.extend(net.score(x, seq) for net, x in extra["verifiers"])
                ratings = [net.score(x, seq) for net, x in extra["graders"]]
                if ratings:
                    grades.append(torch.stack(ratings).mean(0))
                cs = [net.score(x, seq) for net, x in extra.get("concepts", [])]
                if cs:
                    concepts.append(torch.stack(cs).mean(0))
                rs = [net.score(x, seq) for net, x in extra.get("roles", [])]
                if rs:
                    roles.append(torch.stack(rs).mean(0))
                ps = [net.score(x, seq) for net, x in extra.get("phrases", [])]
                if ps:
                    phrases.append(torch.stack(ps).mean(0))
                ds = [net.score(x, seq) for net, x in extra.get("denoisers", [])]
                if ds:
                    clean.append(torch.stack(ds).mean(0))
                ks = [net.score(x, seq) for net, x in extra.get("kernels", [])]
                if ks:
                    kernels.append(torch.stack(ks).mean(0))
            verify.append(torch.stack(checks).mean(0))
        language = torch.cat(likelihood, 1)
        lex = torch.cat(lex, 1)
        semantics = torch.cat(semantics, 1)
        means = (
            centers
            if centers is not None
            else (
                F.normalize(lex[:, :count].mean(1)),
                F.normalize(semantics[:, :count].mean(1)),
            )
        )
        scores = [
            language,
            (lex * lexical[:, None]).sum(-1),
            (lex * means[0][:, None]).sum(-1),
            (semantics * means[1][:, None]).sum(-1),
            torch.cat(verify, 1),
        ]
        scores.append(torch.cat(grades, 1) if grades else torch.zeros_like(language))
        scores.append(
            torch.cat(concepts, 1) if concepts else torch.zeros_like(language)
        )
        scores.append(torch.cat(roles, 1) if roles else torch.zeros_like(language))
        scores.append(torch.cat(phrases, 1) if phrases else torch.zeros_like(language))
        scores.append(torch.cat(clean, 1) if clean else torch.zeros_like(language))
        scores.append(torch.cat(kernels, 1) if kernels else torch.zeros_like(language))
        scores.extend([torch.cat(token_mixture, 1), torch.cat(sentence_mixture, 1)])
        return scores, means

    scores, centers = evidence(candidates)
    original_count = candidates.shape[1]
    expanded = {f"risk{i}" for i in range(27, 145)}
    if any(name in expanded for name in names):
        from compose import propose

        ranking = sum(w * s for w, s in zip(PROFILES["risk27"], scores))
        proposed = propose(candidates, ranking, extra["vocab"], 32)
        if extra.get("denoisers") and any(
            name in {f"risk{i}" for i in range(30, 145)} for name in names
        ):
            editor, feature = extra["denoisers"][0]
            winners = (
                ranking.topk(7).indices[:, :, None].expand(-1, -1, candidates.size(-1))
            )
            edited = editor.edits(feature, candidates.gather(1, winners))
            proposed = torch.cat(
                [proposed, F.pad(edited, (0, proposed.size(-1) - edited.size(-1)))], 1
            )
        other, _ = evidence(proposed, centers)
        width = max(candidates.size(-1), proposed.size(-1))
        candidates = torch.cat(
            [
                F.pad(candidates, (0, width - candidates.size(-1))),
                F.pad(proposed, (0, width - proposed.size(-1))),
            ],
            1,
        )
        scores = [torch.cat([a, b], 1) for a, b in zip(scores, other)]
    if any(57 <= int(name[4:]) <= 64 for name in names if name.startswith("risk")):
        from compose import adjust

        weights = PROFILES["risk57"]
        ranking = sum(w * s for w, s in zip(weights, scores))
        revisions = adjust(candidates, ranking, extra["vocab"])
        changed, _ = evidence(revisions, centers)
        width = max(candidates.size(-1), revisions.size(-1))
        candidates = torch.cat(
            [
                F.pad(candidates, (0, width - candidates.size(-1))),
                F.pad(revisions, (0, width - revisions.size(-1))),
            ],
            1,
        )
        scores = [torch.cat([a, b], 1) for a, b in zip(scores, changed)]
    pll_names = [
        key
        for key in names
        if key.startswith("risk")
        and (41 <= int(key[4:]) <= 48 or 57 <= int(key[4:]) <= 64)
    ]
    shortlist = None
    if pll_names:
        expected = sum(w * s for w, s in zip(PROFILES[pll_names[0]], scores))
        shortlist = expected.topk(24).indices
        choices = candidates.gather(
            1, shortlist[:, :, None].expand(-1, -1, candidates.size(-1))
        )
        measurements = [net.masked_score(x, choices) for net, x in extra["denoisers"]]
        pll, benefit = [torch.stack(values).mean(0) for values in zip(*measurements)]
        coefficients = [
            (0.12, 0),
            (0.25, 0),
            (0.45, 0),
            (0.15, 0.25),
            (0.30, 0.35),
            (0.35, 0.7),
            (0, 0.5),
            (0.6, 0.5),
        ]
        subset = expected.gather(1, shortlist)
    refined = {}
    joint_names = [
        name
        for name in names
        if name.startswith("risk") and 117 <= int(name[4:]) <= 132
    ]
    if joint_names or any(
        name.startswith("risk") and 65 <= int(name[4:]) <= 80 for name in names
    ):
        # Estimate a reference distribution from image-grounded candidates, discounting
        # low-confidence samples in both word overlap and learned semantic space.
        normalized = []
        for score in scores:
            base = score[:, :original_count]
            normalized.append(
                (
                    (score - base.mean(1, keepdim=True))
                    / base.std(1, keepdim=True).clamp_min(0.035)
                ).clamp(-5, 5)
            )
        lexical_vectors = words_vector(candidates, idf)
        semantic_vectors = verifier.encode_text(candidates.flatten(0, 1))[0].reshape(
            n, candidates.size(1), -1
        )
        mixtures = [
            [0.16, 0.05, 0.08, 0, 0.16, 0.17, 0.28, 0.05, 0, 0.05],
            [0.09, 0.03, 0.07, 0, 0.18, 0.22, 0.27, 0.08, 0, 0.06],
            [0.10, 0.04, 0.05, 0, 0.16, 0.19, 0.28, 0.08, 0, 0.10],
            [0.08, 0.02, 0.04, 0, 0.14, 0.18, 0.32, 0.10, 0, 0.12],
        ]
        for mode in list(names) + (["risk80"] if joint_names else []):
            if not mode.startswith("risk") or not 65 <= int(mode[4:]) <= 80:
                continue
            index = int(mode[4:]) - 65
            signal = sum(w * z for w, z in zip(mixtures[index % 4], normalized))
            reliability = (signal[:, :count] * (1.5 if index < 8 else 3.0)).softmax(1)

            def consensus(v):
                center = F.normalize((reliability[:, :, None] * v[:, :count]).sum(1))
                values = (v * center[:, None]).sum(-1)
                return (values - values.mean(1, keepdim=True)) / values.std(
                    1, keepdim=True
                ).clamp_min(0.05)

            new = (consensus(lexical_vectors) + consensus(semantic_vectors)) / 2
            baseline = sum(w * z for w, z in zip(PROFILES["risk30"], scores))
            baseline = (baseline - baseline.mean(1, keepdim=True)) / baseline.std(
                1, keepdim=True
            ).clamp_min(0.1)
            alpha = 0.35 if index % 8 >= 4 else 0.8
            refined[mode] = (
                alpha * signal
                + (1 - alpha) * baseline
                + (0.18 if index < 8 else 0.32) * new
            )
    if near_context and any(
        key.startswith("risk") and 81 <= int(key[4:]) <= 92 for key in names
    ):
        vals, source, sem = near_context
        query_lex = words_vector(candidates, idf)
        query_sem = verifier.encode_text(candidates.flatten(0, 1))[0].reshape(
            n, candidates.size(1), -1
        )
        for key in names:
            if not key.startswith("risk") or not 81 <= int(key[4:]) <= 92:
                continue
            idx = int(key[4:]) - 81
            alpha = (vals / [0.025, 0.06, 0.12][idx % 3]).softmax(1)
            l = F.normalize((words_vector(source, idf) * alpha[:, :, None]).sum(1))
            v = F.normalize((sem * alpha[:, :, None]).sum(1))
            neighbor = 0.6 * (query_lex * l[:, None]).sum(-1) + 0.4 * (
                query_sem * v[:, None]
            ).sum(-1)
            base = sum(w * z for w, z in zip(PROFILES["risk30"], scores))
            boost = [0.6, 1.5, 3.0, 5.0][idx // 3] * (
                0.5 + 2 * (vals[:, 0] - 0.5).clamp(0, 0.5)
            )
            refined[key] = base + boost[:, None] * neighbor
    judged = {}
    judge_names = [
        key for key in names if key.startswith("risk") and 93 <= int(key[4:]) <= 104
    ]
    if judge_names:
        baseline = sum(w * z for w, z in zip(PROFILES["risk30"], scores))
        shortlist = baseline.topk(20).indices
        options = candidates.gather(
            1, shortlist[:, :, None].expand(-1, -1, candidates.size(-1))
        )
        signals = [judge.score(x, options) for judge, x in extra["judges"]]
        default = baseline.gather(1, shortlist)
        for mode in judge_names:
            idx = int(mode[4:]) - 93
            if idx // 4 == 0:
                signal = signals[0]
            elif idx // 4 == 1:
                signal = signals[-1]
            else:
                signal = torch.stack(signals).mean(0)
            joint = default + [0.4, 1.0, 2.0, 3.5][idx % 4] * signal
            judged[mode] = options[torch.arange(n, device=beam.device), joint.argmax(1)]
    style_names = [
        key for key in names if key.startswith("risk") and 105 <= int(key[4:]) <= 116
    ]
    if style_names:
        baseline = sum(w * z for w, z in zip(PROFILES["risk30"], scores))
        shortlist = baseline.topk(32).indices
        opts = candidates.gather(
            1, shortlist[:, :, None].expand(-1, -1, candidates.size(-1))
        )
        fluency = extra["styles"][0][0].score(opts).clamp(-4, 4)
        for key in style_names:
            idx = int(key[4:]) - 105
            base = baseline.gather(1, shortlist)
            if idx // 4 == 1:
                flu = fluency.clamp_max(0)
            elif idx // 4 == 2:
                flu = torch.nn.functional.logsigmoid(fluency)
            else:
                flu = fluency
            joint = base + [0.06, 0.15, 0.30, 0.6][idx % 4] * flu
            judged[key] = opts[torch.arange(n, device=beam.device), joint.argmax(1)]
    if joint_names:
        calibrated = refined["risk80"]
        raw = sum(w * z for w, z in zip(PROFILES["risk30"], scores))
        raw = (raw - raw.mean(1, keepdim=True)) / raw.std(1, keepdim=True).clamp_min(
            0.1
        )
        base = 0.72 * calibrated + 0.28 * raw
        shortlist = base.topk(24).indices
        opts = candidates.gather(
            1, shortlist[:, :, None].expand(-1, -1, candidates.size(-1))
        )
        flu = extra["styles"][0][0].score(opts).clamp(-4.0, 3.0)
        pair = torch.stack([j.score(x, opts) for j, x in extra["judges"]]).mean(0)
        nb = torch.zeros_like(pair)
        if near_context:
            vals, source, sem = near_context
            alpha = (vals / 0.065).softmax(1)
            l = F.normalize((words_vector(source, idf) * alpha[:, :, None]).sum(1))
            v = F.normalize((sem * alpha[:, :, None]).sum(1))
            a = words_vector(opts, idf)
            b = verifier.encode_text(opts.flatten(0, 1))[0].reshape(n, opts.size(1), -1)
            nb = (0.60 * (a * l[:, None]).sum(-1) + 0.40 * (b * v[:, None]).sum(-1)) * (
                0.5 + 2 * (vals[:, 0] - 0.5).clamp(0, 0.5)
            )[:, None]
        for key in joint_names:
            i = int(key[4:]) - 117
            weight = [0.02, 0.07, 0.14, 0.24][i % 4]
            influence = [0.35, 0.85, 1.6, 2.5][i // 4]
            joint = (
                base.gather(1, shortlist)
                + weight * F.logsigmoid(flu)
                + influence * pair
                + (0.5 if i % 2 else 0.0) * nb
            )
            judged[key] = opts[torch.arange(n, device=beam.device), joint.argmax(1)]
    pref_names = [
        key for key in names if key.startswith("risk") and 133 <= int(key[4:]) <= 144
    ]
    if pref_names:
        baseline = sum(w * z for w, z in zip(PROFILES["risk30"], scores))
        shortlist = baseline.topk(28).indices
        options = candidates.gather(
            1, shortlist[:, :, None].expand(-1, -1, candidates.size(-1))
        )
        margins = []
        for (net, x), h in zip(extra["preferences"], [0, 3]):

            def base_lik(seq):
                k = seq.shape[1]
                flat = seq.flatten(0, 1)
                target = flat[:, 1:]
                logits = (
                    heads[h].language(repeated(memories[h], k), flat[:, :-1]).float()
                )
                lp = logits.log_softmax(-1).gather(-1, target[:, :, None]).squeeze(-1)
                return (
                    (lp * (target != PAD)).sum(1) / (target != PAD).sum(1).clamp_min(1)
                ).reshape(n, k)

            prior = torch.cat([base_lik(t) for t in options.split(8, 1)], 1)
            margins.append(net.score(x, options) - prior)
        for mode in pref_names:
            i = int(mode[4:]) - 133
            signal = (
                margins[0]
                if i // 4 == 0
                else margins[-1]
                if i // 4 == 1
                else torch.stack(margins).mean(0)
            )
            joint = (
                baseline.gather(1, shortlist) + [0.35, 0.8, 1.6, 3.2][i % 4] * signal
            )
            judged[mode] = options[torch.arange(n, device=beam.device), joint.argmax(1)]
    result = {}
    for key in names:
        if key in judged:
            result[key] = judged[key]
        elif key in refined:
            result[key] = candidates[
                torch.arange(n, device=beam.device), refined[key].argmax(1)
            ]
        elif key in pll_names:
            a, b = coefficients[(int(key[4:]) - 41) % 8]
            pick = (subset + a * pll + b * benefit).argmax(1)
            result[key] = choices[torch.arange(n, device=beam.device), pick]
        elif key in PROFILES:
            joint = sum(w * s for w, s in zip(PROFILES[key], scores))
            if int(key[4:]) in range(49, 57):
                tok, sent, fluency = [
                    (0.5, 0, 0.7),
                    (1, 0, 0.7),
                    (0, 1, 0.7),
                    (0.5, 0.5, 0.7),
                    (0.5, 0.5, 1.0),
                    (0.5, 0.5, 0.4),
                    (0.25, 0.75, 0.5),
                    (1, 0, 0.4),
                ][int(key[4:]) - 49]
                joint = (
                    joint
                    - PROFILES[key][0] * scores[0]
                    + fluency
                    * (
                        (1 - tok - sent) * scores[0]
                        + tok * scores[-2]
                        + sent * scores[-1]
                    )
                )
            if key not in expanded:
                joint = joint[:, :original_count]
            result[key] = candidates[
                torch.arange(n, device=beam.device), joint.argmax(1)
            ]
    return result
