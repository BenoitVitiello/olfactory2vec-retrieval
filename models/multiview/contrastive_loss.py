"""Contrastive losses for multi-view fragrance embeddings."""

from __future__ import annotations

import itertools

import torch


def symmetric_info_nce(left: torch.Tensor, right: torch.Tensor, temperature: float = 0.12) -> torch.Tensor:
    """Symmetric InfoNCE for matched rows across two views."""

    scale = max(float(temperature), 1e-6)
    logits = left @ right.T / scale
    labels = torch.arange(left.shape[0], dtype=torch.long, device=left.device)
    left_loss = torch.nn.functional.cross_entropy(logits, labels)
    right_loss = torch.nn.functional.cross_entropy(logits.T, labels)
    return 0.5 * (left_loss + right_loss)


def multiview_infonce_loss(
    view_embeddings: dict[str, torch.Tensor],
    temperature: float = 0.12,
    availability_masks: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Average symmetric InfoNCE across all available same-perfume view pairs."""

    names = sorted(view_embeddings)
    if len(names) < 2:
        return next(iter(view_embeddings.values())).sum() * 0.0
    masks = availability_masks or {}
    losses: list[torch.Tensor] = []
    for left, right in itertools.combinations(names, 2):
        mask = torch.ones(
            view_embeddings[left].shape[0],
            dtype=torch.bool,
            device=view_embeddings[left].device,
        )
        if left in masks:
            mask = mask & masks[left].to(device=mask.device, dtype=torch.bool).reshape(-1)
        if right in masks:
            mask = mask & masks[right].to(device=mask.device, dtype=torch.bool).reshape(-1)
        if int(mask.sum()) < 2:
            continue
        losses.append(
            symmetric_info_nce(
                view_embeddings[left][mask],
                view_embeddings[right][mask],
                temperature=temperature,
            )
        )
    if not losses:
        return next(iter(view_embeddings.values())).sum() * 0.0
    return torch.stack(losses).mean()


def graph_triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor | None = None,
    margin: float = 0.2,
) -> torch.Tensor:
    """Triplet loss in cosine-distance space for optional graph supervision."""

    pos_distance = 1.0 - (anchor * positive).sum(dim=1)
    neg_distance = 1.0 - (anchor * negative).sum(dim=1)
    values = torch.relu(pos_distance - neg_distance + float(margin))
    if weights is None:
        return values.mean()
    weights = weights.to(values.device, dtype=values.dtype)
    weights = weights / torch.clamp(weights.mean(), min=1e-6)
    return torch.mean(values * weights)


def graph_supervised_contrastive_loss(
    anchor_embeddings: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    anchor_indices: torch.Tensor,
    candidate_indices: torch.Tensor,
    positive_targets: dict[int, set[int] | dict[int, float]],
    weights: torch.Tensor | None = None,
    temperature: float = 0.07,
    hard_negative_temperature: float | None = None,
) -> torch.Tensor:
    """Supervised contrastive loss where graph positives define positives.

    Candidates can contain both graph-positive perfumes and hard negatives.
    Any candidate that is a known graph positive for the anchor is treated as a
    positive; all other candidates are treated as negatives.
    """

    if candidate_embeddings.shape[0] == 0:
        return anchor_embeddings.sum() * 0.0
    uses_pair_weights = any(isinstance(value, dict) for value in positive_targets.values())
    positive_weight_matrix = torch.zeros(
        (anchor_embeddings.shape[0], candidate_embeddings.shape[0]),
        dtype=anchor_embeddings.dtype,
        device=anchor_embeddings.device,
    )
    anchor_cpu = anchor_indices.detach().cpu().tolist()
    candidate_cpu = candidate_indices.detach().cpu().tolist()
    for row_idx, anchor_idx in enumerate(anchor_cpu):
        positives = positive_targets.get(int(anchor_idx), set())
        for col_idx, candidate_idx in enumerate(candidate_cpu):
            if isinstance(positives, dict):
                positive_weight = float(positives.get(int(candidate_idx), 0.0))
                if positive_weight > 0:
                    positive_weight_matrix[row_idx, col_idx] = positive_weight
            elif int(candidate_idx) in positives:
                positive_weight_matrix[row_idx, col_idx] = 1.0

    positive_mask = positive_weight_matrix > 0
    valid = positive_mask.any(dim=1)
    if not valid.any():
        return anchor_embeddings.sum() * 0.0

    logits = anchor_embeddings @ candidate_embeddings.T
    pos_temp = max(float(temperature), 1e-6)
    neg_temp = max(float(hard_negative_temperature or temperature), 1e-6)
    logits = torch.where(positive_mask, logits / pos_temp, logits / neg_temp)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits)
    denominator = exp_logits.sum(dim=1).clamp_min(1e-12)
    if uses_pair_weights:
        log_prob = logits - torch.log(denominator).unsqueeze(1)
        positive_weight_sum = positive_weight_matrix.sum(dim=1).clamp_min(1e-12)
        losses = -((log_prob * positive_weight_matrix).sum(dim=1) / positive_weight_sum)
    else:
        positive_mass = (exp_logits * positive_mask.float()).sum(dim=1).clamp_min(1e-12)
        losses = -(torch.log(positive_mass) - torch.log(denominator))
    if weights is not None:
        weights = weights.to(losses.device, dtype=losses.dtype)
        weights = weights / torch.clamp(weights.mean(), min=1e-6)
        losses = losses * weights
    return losses[valid].mean()
