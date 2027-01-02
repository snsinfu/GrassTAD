from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from logging import getLogger

from grasstad.matrix import MaskedBandedScore

LOG = getLogger(__name__)


@dataclass(frozen=True)
class FlatDomain:
    start_bin: int
    end_bin: int
    mean: float
    score: float


def _flank_baseline(score: MaskedBandedScore, start_bin: int, end_bin: int) -> float:
    flank_means: list[float] = []
    for side in ("left", "right"):
        flank_sum, flank_count = score.flank_stats(start_bin, end_bin, side)
        if flank_count > 0.0:
            flank_means.append(flank_sum / flank_count)
    return max(flank_means) if flank_means else 0.0


def call_overlap(
    score: MaskedBandedScore,
    pairs_by_scale: list[set[tuple[int, int]]],
    *,
    penalty: float,
) -> list[FlatDomain]:
    """Call flat domains independently at each scale and union the results.

    Args:
        score: Masked frequency-score band for one chromosome.
        pairs_by_scale: Allowed boundary pairs for each window scale.
        penalty: Score penalty in frequency-score units.

    Returns:
        Deduplicated flat domains ordered by start bin, end bin, and score.
    """
    # Same interval can be selected at several scales; keep its best score.
    selected_by_interval: dict[tuple[int, int], FlatDomain] = {}

    for scale_pairs in pairs_by_scale:
        if not scale_pairs:
            continue

        boundaries = sorted({boundary for pair in scale_pairs for boundary in pair})
        boundary_index = {boundary: index for index, boundary in enumerate(boundaries)}

        # The DP table maps (start_bin, end_bin) to (interval score, full block mean).
        interval_scores: dict[tuple[int, int], tuple[float, float]] = {}

        for start_bin, end_bin in scale_pairs:
            if start_bin >= end_bin:
                continue
            block_sum, block_count = score.block_stats(start_bin, end_bin)
            if block_count <= 0.0:
                continue
            block_mean = block_sum / block_count
            baseline = _flank_baseline(score, start_bin, end_bin)
            interval_score = block_mean - baseline - penalty
            if interval_score > 0.0:
                interval_scores[(start_bin, end_bin)] = (interval_score, block_mean)

        if not interval_scores:
            continue

        # Maps right boundary index to (left boundary index, score, block mean)
        # triples for intervals ending at that boundary.
        by_right: dict[int, list[tuple[int, float, float]]] = {}
        for (start_bin, end_bin), (interval_score, block_mean) in interval_scores.items():
            by_right.setdefault(boundary_index[end_bin], []).append(
                (boundary_index[start_bin], interval_score, block_mean)
            )

        # Flat weighted-interval scheduling: `scores[i]` is the best total score
        # using intervals whose right boundary is at or before `boundaries[i]`.
        # `choices[i]` is the left boundary index of the rightmost chosen
        # interval, or -1 when boundary `i` is skipped.
        boundary_count = len(boundaries)
        scores = [0.0] * boundary_count
        choices = [-1] * boundary_count
        for right_index in range(1, boundary_count):
            best_score = scores[right_index - 1]
            best_choice = -1
            for left_index, interval_score, _ in by_right.get(right_index, []):
                candidate = scores[left_index] + interval_score
                if candidate > best_score:
                    best_score = candidate
                    best_choice = left_index
            scores[right_index] = best_score
            choices[right_index] = best_choice

        # Trace choices from the rightmost boundary; reverse to get sequence-
        # ordered domains for this scale.
        selected_reversed: list[FlatDomain] = []
        current_right = boundary_count - 1
        while current_right > 0:
            left_index = choices[current_right]
            if left_index == -1:
                current_right -= 1
                continue
            start_bin = boundaries[left_index]
            end_bin = boundaries[current_right]
            interval_score, block_mean = interval_scores[(start_bin, end_bin)]
            selected_reversed.append(
                FlatDomain(
                    start_bin=start_bin,
                    end_bin=end_bin,
                    mean=block_mean,
                    score=interval_score,
                )
            )
            current_right = left_index
        selected_reversed.reverse()

        # Merge scale results, keeping the highest score for identical spans.
        for domain in selected_reversed:
            key = (domain.start_bin, domain.end_bin)
            existing = selected_by_interval.get(key)
            if existing is None or domain.score > existing.score:
                selected_by_interval[key] = domain

    domains = sorted(
        selected_by_interval.values(),
        key=lambda domain: (domain.start_bin, domain.end_bin, -domain.score),
    )
    LOG.debug("Selected %d overlapping domains", len(domains))
    return domains


def _cluster_key(bin_index: int, boundary_clusters: Mapping[int, int]) -> tuple[int, int]:
    """Return a hashable cluster key, with a unique fallback for unmapped bins."""
    cluster_id = boundary_clusters.get(bin_index)
    if cluster_id is None:
        return (1, bin_index)
    return (0, cluster_id)


def deduplicate_domains(
    domains: Sequence[FlatDomain],
    boundary_clusters: Mapping[int, int],
) -> list[FlatDomain]:
    """Keep the highest-scoring domain for each endpoint cluster pair.

    Args:
        domains: Flat domains from `call_overlap`.
        boundary_clusters: Mapping from candidate boundary bin to boundary
            cluster ID. Missing entries are treated as unique singleton clusters.

    Returns:
        Domains deduplicated by `(start_cluster, end_cluster)` and ordered by
        start bin, end bin, and descending score.
    """
    selected: dict[tuple[tuple[int, int], tuple[int, int]], FlatDomain] = {}
    for domain in domains:
        key = (
            _cluster_key(domain.start_bin, boundary_clusters),
            _cluster_key(domain.end_bin, boundary_clusters),
        )
        existing = selected.get(key)
        if existing is None or (
            domain.score > existing.score
            or (
                domain.score == existing.score
                and (domain.start_bin, domain.end_bin) < (existing.start_bin, existing.end_bin)
            )
        ):
            selected[key] = domain

    deduplicated = sorted(
        selected.values(),
        key=lambda domain: (domain.start_bin, domain.end_bin, -domain.score),
    )
    LOG.debug("Deduplicated %d domains to %d", len(domains), len(deduplicated))
    return deduplicated
