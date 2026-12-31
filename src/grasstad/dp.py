from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger

from grasstad.matrix import MaskedBandedScore
from grasstad.types import TadNode

LOG = getLogger(__name__)


@dataclass(frozen=True)
class _PartitionResult:
    """Result of scoring one candidate interval in the partition DP."""

    score: float
    node: TadNode | None
    emitted_nodes: list[TadNode]


def _best_partition(
    left: int,
    right: int,
    predecessors: dict[int, list[int]],
    results: dict[tuple[int, int], _PartitionResult],
) -> tuple[float, list[tuple[int, int]]]:
    """Find the best partition of a boundary range into allowed segments."""
    # Prefix DP: best_scores[i] is the best total subtree score for a
    # partition of boundary indices left..i. The whole range is also an
    # implicit zero-score candidate so a parent may choose no children.
    best_scores: dict[int, float] = {left: 0.0}
    choices: dict[int, int] = {}

    for i in range(left + 1, right + 1):
        best_score = float("-inf")
        best_j: int | None = None
        # Try every allowed segment ending at boundary i.
        for j in predecessors.get(i, ()):
            if j < left:
                continue
            if j == left and i == right:
                # The whole range as one segment means no child partition.
                value = 0.0
            else:
                result = results.get((j, i))
                if result is None:
                    continue
                value = result.score
            previous = best_scores.get(j)
            if previous is None:
                continue
            candidate = previous + value
            # Prefer the leftmost split on ties, selecting the no-child option
            # when all partitions score zero.
            if candidate > best_score or (
                candidate == best_score and (best_j is None or j < best_j)
            ):
                best_score = candidate
                best_j = j

        if i == right:
            # Always allow the whole range even if it is not an allowed pair.
            candidate = 0.0
            if candidate > best_score or (
                candidate == best_score and (best_j is None or left < best_j)
            ):
                best_score = candidate
                best_j = left
        if best_j is not None:
            best_scores[i] = best_score
            choices[i] = best_j

    if right not in best_scores:
        return 0.0, []
    best_sum = best_scores[right]
    segments: list[tuple[int, int]] = []
    current = right
    while current > left:
        previous = choices[current]
        segments.append((previous, current))
        current = previous
    segments.reverse()
    if best_sum <= 0.0 or len(segments) == 1:
        return 0.0, []
    return best_sum, segments


def _partition_children(
    segments: list[tuple[int, int]],
    results: dict[tuple[int, int], _PartitionResult],
) -> list[TadNode]:
    """Collect emitted nodes from partition segments, promoting descendants."""
    children: list[TadNode] = []
    for segment in segments:
        result = results[segment]
        if result.node is not None:
            children.append(result.node)
        else:
            children.extend(result.emitted_nodes)
    return children


def _interval_stats(
    score: MaskedBandedScore,
    start_bin: int,
    end_bin: int,
    children: list[TadNode],
) -> tuple[float, float, float]:
    """Return exclusive sums and counts plus the full block mean."""
    total_sum, total_count = score.block_stats(start_bin, end_bin)
    children_sum = 0.0
    children_count = 0.0
    previous_end: int | None = None
    for child in children:
        child_sum, child_count = score.block_stats(child.start_bin, child.end_bin)
        children_sum += child_sum
        children_count += child_count
        if previous_end is not None and child.start_bin == previous_end:
            shared_score, shared_weight = score.diagonal_cell(child.start_bin)
            children_sum -= shared_score
            children_count -= shared_weight
        previous_end = child.end_bin
    block_mean = total_sum / total_count if total_count > 0.0 else 0.0
    return total_sum - children_sum, total_count - children_count, block_mean


def _flank_baseline(score: MaskedBandedScore, start_bin: int, end_bin: int) -> float:
    """Return the larger valid flank mean, or zero when no flank is valid."""
    flank_means: list[float] = []
    for side in ("left", "right"):
        flank_sum, flank_count = score.flank_stats(start_bin, end_bin, side)
        if flank_count > 0.0:
            flank_means.append(flank_sum / flank_count)
    return max(flank_means) if flank_means else 0.0


def call_partition(
    score: MaskedBandedScore,
    allowed_pairs: set[tuple[int, int]],
    *,
    penalty: float,
    min_size: int,
    max_size: int,
) -> list[TadNode]:
    """Call nested TADs by partitioning each interval into child intervals.

    The whole chromosome is a hidden root that is never emitted. Its emitted
    partition segments become the level-1 roots of the returned forest.
    """
    n_bins = score.values.n_bins
    if n_bins < 2 or not allowed_pairs or max_size <= 0:
        LOG.debug("Selected 0 root TADs")
        return []

    boundary_bins = sorted(
        {0, n_bins - 1} | {boundary for pair in allowed_pairs for boundary in pair}
    )
    boundary_index = {boundary: index for index, boundary in enumerate(boundary_bins)}
    allowed_index_pairs = {
        (boundary_index[left], boundary_index[right])
        for left, right in allowed_pairs
        if 0 <= left < right < n_bins
    }
    if not allowed_index_pairs:
        LOG.debug("Selected 0 root TADs")
        return []

    # Group allowed intervals by boundary span and index their predecessors.
    predecessors: dict[int, list[int]] = {}
    allowed_by_span: dict[int, list[tuple[int, int]]] = {}
    for left_index, right_index in sorted(allowed_index_pairs):
        predecessors.setdefault(right_index, []).append(left_index)
        allowed_by_span.setdefault(right_index - left_index, []).append((left_index, right_index))
    for values in predecessors.values():
        values.sort()

    results: dict[tuple[int, int], _PartitionResult] = {}

    def evaluate(left_index: int, right_index: int) -> _PartitionResult:
        # Intervals shorter than min_size and longer than max_size are fillers
        # only; the latter still recurse so valid descendants can be promoted.
        start_bin = boundary_bins[left_index]
        end_bin = boundary_bins[right_index]
        length = end_bin - start_bin + 1
        if length < min_size:
            return _PartitionResult(score=0.0, node=None, emitted_nodes=[])

        best_sum, segments = _best_partition(left_index, right_index, predecessors, results)
        children = _partition_children(segments, results)
        if length > max_size:
            return _PartitionResult(score=best_sum, node=None, emitted_nodes=children)

        exclusive_sum, exclusive_count, block_mean = _interval_stats(
            score, start_bin, end_bin, children
        )
        if exclusive_count > 0.0:
            exclusive_mean = exclusive_sum / exclusive_count
            delta = exclusive_mean - _flank_baseline(score, start_bin, end_bin) - penalty
        else:
            delta = float("-inf")

        full_score = best_sum + delta
        if full_score > 0.0:
            node = TadNode(
                start_bin=start_bin,
                end_bin=end_bin,
                mean=float(block_mean),
                score=float(full_score),
                children=children,
            )
            return _PartitionResult(
                score=float(full_score),
                node=node,
                emitted_nodes=[node],
            )
        return _PartitionResult(score=0.0, node=None, emitted_nodes=children)

    # Evaluate in increasing span order so every child result is available.
    for span in sorted(allowed_by_span):
        for left_index, right_index in allowed_by_span[span]:
            results[(left_index, right_index)] = evaluate(left_index, right_index)

    # Partition the hidden whole-chromosome root and promote its segments.
    _, root_segments = _best_partition(0, len(boundary_bins) - 1, predecessors, results)
    roots = _partition_children(root_segments, results)
    LOG.debug("Selected %d root TADs", len(roots))
    return roots
