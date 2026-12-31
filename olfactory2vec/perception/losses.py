"""Metric-learning losses for perfume similarity training."""

from __future__ import annotations

import torch


def contrastive_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    margin: float = 0.25,
) -> torch.Tensor:
    """Cosine contrastive loss with explicit negative margin."""

    pos_distance = 1.0 - (source * positive).sum(dim=1)
    neg_similarity = (source * negative).sum(dim=1)
    neg_penalty = torch.relu(neg_similarity - margin)
    return _weighted_mean(pos_distance + neg_penalty, weights)


def triplet_margin_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    """Triplet margin loss in cosine-distance space."""

    pos_distance = 1.0 - (source * positive).sum(dim=1)
    neg_distance = 1.0 - (source * negative).sum(dim=1)
    return _weighted_mean(torch.relu(pos_distance - neg_distance + margin), weights)


def pairwise_ranking_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    margin: float = 0.1,
) -> torch.Tensor:
    """Pairwise hinge ranking loss: positives should outrank negatives."""

    pos = (source * positive).sum(dim=1)
    neg = (source * negative).sum(dim=1)
    return _weighted_mean(torch.relu(margin - pos + neg), weights)


def bpr_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Bayesian personalized ranking loss for retrieval."""

    pos = (source * positive).sum(dim=1)
    neg = (source * negative).sum(dim=1)
    return _weighted_mean(-torch.nn.functional.logsigmoid(pos - neg), weights)


def multi_similarity_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 40.0,
    base: float = 0.5,
) -> torch.Tensor:
    """Compact multi-similarity loss for one positive and one sampled negative."""

    pos = (source * positive).sum(dim=1)
    neg = (source * negative).sum(dim=1)
    pos_term = torch.log1p(torch.exp(-alpha * (pos - base))) / alpha
    neg_term = torch.log1p(torch.exp(beta * (neg - base))) / beta
    return _weighted_mean(pos_term + neg_term, weights)


def circle_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    margin: float = 0.25,
    gamma: float = 32.0,
) -> torch.Tensor:
    """Circle loss with one positive and one sampled negative per source."""

    sp = (source * positive).sum(dim=1)
    sn = (source * negative).sum(dim=1)
    ap = torch.clamp_min(1 + margin - sp.detach(), 0.0)
    an = torch.clamp_min(sn.detach() + margin, 0.0)
    logit_p = -gamma * ap * (sp - (1 - margin))
    logit_n = gamma * an * (sn - margin)
    losses = torch.nn.functional.softplus(torch.logsumexp(torch.stack([logit_p, logit_n], dim=1), dim=1))
    return _weighted_mean(losses, weights)


def sampled_softmax_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    temperature: float = 0.12,
) -> torch.Tensor:
    """Sampled softmax retrieval loss over one positive and one explicit negative."""

    pos = (source * positive).sum(dim=1) / max(float(temperature), 1e-6)
    neg = (source * negative).sum(dim=1) / max(float(temperature), 1e-6)
    logits = torch.stack([pos, neg], dim=1)
    target = torch.zeros(source.shape[0], dtype=torch.long, device=source.device)
    losses = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    return _weighted_mean(losses, weights)


def proxy_anchor_batch_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    margin: float = 0.1,
    alpha: float = 32.0,
) -> torch.Tensor:
    """Proxy-anchor approximation using in-batch positive targets as proxies."""

    proxies = torch.nn.functional.normalize(positive.detach(), dim=1)
    source_sim = source @ proxies.T
    labels = torch.arange(source.shape[0], device=source.device)
    pos_sim = source_sim[torch.arange(source.shape[0], device=source.device), labels]
    neg_mask = ~torch.eye(source.shape[0], dtype=torch.bool, device=source.device)
    neg_sim = source_sim.masked_fill(~neg_mask, -1e9)
    pos_term = torch.log1p(torch.exp(-alpha * (pos_sim - margin)))
    neg_term = torch.log1p(torch.exp(alpha * (neg_sim + margin))).sum(dim=1)
    explicit_neg = torch.relu((source * negative).sum(dim=1) + margin)
    return _weighted_mean(pos_term + neg_term + explicit_neg, weights)


def ntxent_loss(
    source: torch.Tensor,
    positive: torch.Tensor,
    weights: torch.Tensor,
    temperature: float = 0.12,
) -> torch.Tensor:
    """InfoNCE/NT-Xent with in-batch positives."""

    logits = source @ positive.T / max(float(temperature), 1e-6)
    target = torch.arange(source.shape[0], device=source.device)
    losses = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    return _weighted_mean(losses, weights)


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    temperature: float = 0.12,
) -> torch.Tensor:
    """Supervised contrastive loss over source/target nodes in a batch."""

    logits = embeddings @ embeddings.T / max(float(temperature), 1e-6)
    logits = logits - torch.max(logits, dim=1, keepdim=True).values.detach()
    eye = torch.eye(embeddings.shape[0], dtype=torch.bool, device=embeddings.device)
    label_match = labels[:, None] == labels[None, :]
    positive_mask = label_match & ~eye
    exp_logits = torch.exp(logits) * (~eye).float()
    denom = exp_logits.sum(dim=1).clamp_min(1e-12)
    log_prob = logits - torch.log(denom[:, None])
    positive_counts = positive_mask.sum(dim=1).clamp_min(1)
    losses = -(log_prob * positive_mask.float()).sum(dim=1) / positive_counts
    valid = positive_mask.any(dim=1)
    if not valid.any():
        return embeddings.sum() * 0.0
    expanded_weights = weights.repeat_interleave(2)[: embeddings.shape[0]]
    return _weighted_mean(losses[valid], expanded_weights[valid])


def metric_loss(
    loss_name: str,
    source: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    margin: float = 0.2,
    temperature: float = 0.12,
) -> torch.Tensor:
    """Dispatch one configured metric-learning loss."""

    name = loss_name.lower().replace("-", "_")
    if name == "contrastive":
        return contrastive_loss(source, positive, negative, weights, margin=margin)
    if name in {"triplet", "triplet_margin"}:
        return triplet_margin_loss(source, positive, negative, weights, margin=margin)
    if name in {"ranking", "pairwise_ranking", "hinge"}:
        return pairwise_ranking_loss(source, positive, negative, weights, margin=margin)
    if name == "bpr":
        return bpr_loss(source, positive, negative, weights)
    if name in {"multi_similarity", "multisimilarity"}:
        return multi_similarity_loss(source, positive, negative, weights)
    if name == "circle":
        return circle_loss(source, positive, negative, weights, margin=margin)
    if name in {"proxy_anchor", "proxyanchor"}:
        return proxy_anchor_batch_loss(source, positive, negative, weights, margin=margin)
    if name in {"sampled_softmax", "softmax"}:
        return sampled_softmax_loss(source, positive, negative, weights, temperature=temperature)
    if name in {"ntxent", "nt_xent", "infonce", "info_nce"}:
        return ntxent_loss(source, positive, weights, temperature=temperature)
    if name in {"supcon", "supervised_contrastive"}:
        embeddings = torch.cat([source, positive], dim=0)
        labels = torch.arange(source.shape[0], device=source.device).repeat(2)
        return supervised_contrastive_loss(embeddings, labels, weights, temperature=temperature)
    raise ValueError(f"Unknown metric-learning loss: {loss_name}")


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(values.device, dtype=values.dtype)
    weights = weights / torch.clamp(weights.mean(), min=1e-6)
    return torch.mean(values * weights)
