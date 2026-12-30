from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger

from grasstad.matrix import MaskedBandedScore
from grasstad.types import TadNode

LOG = getLogger(__name__)


def _reconstruct_forest_indices(
    left: int,
    right: int,
    forest_choice: dict[tuple[int, int], int],
) -> list[tuple[int, int]]:
    """Recover top-level selected intervals from forest backpointers."""
    if right <= left:
        return []

    reversed_intervals: list[tuple[int, int]] = []
    current_right = right
    while current_right > left:
        choice = forest_choice[(left, current_right)]
        if choice == -1:
            current_right -= 1
        elif choice == left:
            reversed_intervals.append((left, current_right))
            break
        else:
            reversed_intervals.append((choice, current_right))
            current_right = choice
    reversed_intervals.reverse()
    return reversed_intervals


def _child_intervals(
    left: int,
    right: int,
    child_choice: int,
    forest_choice: dict[tuple[int, int], int],
    boundary_bins: list[int],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return child interval indices and bin coordinates for a parent state."""
    if child_choice == -1:
        index_intervals = _reconstruct_forest_indices(left, right - 1, forest_choice)
    else:
        index_intervals = _reconstruct_forest_indices(left, child_choice, forest_choice)
        index_intervals.append((child_choice, right))
    bin_intervals = [
        (boundary_bins[child_left], boundary_bins[child_right])
        for child_left, child_right in index_intervals
    ]
    return index_intervals, bin_intervals


def call_forest(
    score: MaskedBandedScore,
    allowed_pairs: set[tuple[int, int]],
    *,
    penalty: float,
    max_size: int,
) -> list[TadNode]:
    """Call nested TADs using the own-score acceptance threshold.

    Args:
        score: Masked frequency-score band for one chromosome.
        allowed_pairs: Allowed `(left_bin, right_bin)` TAD boundary pairs.
        penalty: Score penalty in frequency-score units.
        max_size: Maximum TAD length in bins.

    Returns:
        Root TAD nodes of the selected forest, ordered left to right.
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
    boundary_count = len(boundary_bins)

    # DP tables are keyed by (left_index, right_index) into `boundary_bins`.
    # `node_scores` stores total score (children plus own score) of emitted TADs.
    # `forest_scores` stores the best total score of a non-overlapping forest
    # within the boundary range. `forest_choices` stores the rightmost selected
    # interval's left index, -1 when skipping the right boundary, or
    # `left_index` when the spanning interval itself was emitted.
    nodes: dict[tuple[int, int], TadNode] = {}
    node_scores: dict[tuple[int, int], float] = {}
    forest_scores: dict[tuple[int, int], float] = {}
    forest_choices: dict[tuple[int, int], int] = {}

    # Process left boundaries right-to-left and right boundaries left-to-right
    # so every smaller child interval and child forest is already available.
    for left_index in range(boundary_count - 1, -1, -1):
        for right_index in range(left_index + 1, boundary_count):
            left_bin = boundary_bins[left_index]
            right_bin = boundary_bins[right_index]
            if right_bin - left_bin >= max_size:
                break

            # Best child forest ending at or before this right boundary.
            skip_score = forest_scores.get((left_index, right_index - 1), 0.0)
            child_score = skip_score
            child_choice = -1

            # Try each emitted interval ending at this right boundary as the
            # rightmost top-level TAD in the child forest.
            for candidate_left in range(left_index + 1, right_index):
                candidate_node_score = node_scores.get((candidate_left, right_index))
                if candidate_node_score is None:
                    continue
                candidate_score = forest_scores[(left_index, candidate_left)] + candidate_node_score
                if candidate_score > child_score:
                    child_score = candidate_score
                    child_choice = candidate_left

            if (left_index, right_index) in allowed_index_pairs:
                total_sum, total_count = score.block_stats(left_bin, right_bin)

                # Exclude the union of child TAD squares.
                child_index_intervals, child_bin_intervals = _child_intervals(
                    left_index,
                    right_index,
                    child_choice,
                    forest_choices,
                    boundary_bins,
                )
                children_sum = 0.0
                children_count = 0.0
                previous_child_end: int | None = None
                for child_start, child_end in child_bin_intervals:
                    child_sum, child_count = score.block_stats(child_start, child_end)
                    children_sum += child_sum
                    children_count += child_count
                    if previous_child_end is not None and child_start == previous_child_end:
                        # Adjacent children share one boundary bin and therefore one
                        # diagonal cell, which must be added back only once.
                        shared_score, shared_weight = score.diagonal_cell(child_start)
                        children_sum -= shared_score
                        children_count -= shared_weight
                    previous_child_end = child_end

                exclusive_count = total_count - children_count
                if exclusive_count > 0.0:
                    exclusive_mean = (total_sum - children_sum) / exclusive_count
                else:
                    exclusive_mean = 0.0

                flank_means: list[float] = []
                for side in ("left", "right"):
                    flank_sum, flank_count = score.flank_stats(left_bin, right_bin, side)
                    if flank_count > 0.0:
                        flank_means.append(flank_sum / flank_count)
                flank_baseline = max(flank_means) if flank_means else 0.0

                own_delta = exclusive_mean - flank_baseline - penalty

                if exclusive_count > 0.0 and own_delta > 0.0:
                    children = [nodes[index_pair] for index_pair in child_index_intervals]
                    node = TadNode(
                        start_bin=left_bin,
                        end_bin=right_bin,
                        mean=float(exclusive_mean),
                        score=float(own_delta),
                        children=children,
                    )
                    nodes[(left_index, right_index)] = node
                    node_scores[(left_index, right_index)] = child_score + own_delta
                    forest_scores[(left_index, right_index)] = child_score + own_delta
                    forest_choices[(left_index, right_index)] = left_index
                else:
                    forest_scores[(left_index, right_index)] = child_score
                    forest_choices[(left_index, right_index)] = child_choice
            else:
                forest_scores[(left_index, right_index)] = child_score
                forest_choices[(left_index, right_index)] = child_choice

    # Second DP pass selects the globally optimal roots. It spans the whole
    # chromosome because several separate TADs may be output. Global choices
    # are keyed by right boundary and point to the chosen top-level TAD's left
    # boundary, or -1 when the right boundary is skipped.
    global_scores = [0.0] * boundary_count
    global_choices = [-1] * boundary_count
    nodes_by_right: dict[int, list[tuple[int, float]]] = {}
    for (left_index, right_index), node_score in node_scores.items():
        nodes_by_right.setdefault(right_index, []).append((left_index, node_score))

    for right_index in range(1, boundary_count):
        best_score = global_scores[right_index - 1]
        best_choice = -1
        for left_index, node_score in nodes_by_right.get(right_index, []):
            candidate = global_scores[left_index] + node_score
            if candidate > best_score:
                best_score = candidate
                best_choice = left_index
        global_scores[right_index] = best_score
        global_choices[right_index] = best_choice

    # Trace back from the rightmost boundary. Nodes are collected right to
    # left and then reversed to get sequence-ordered roots.
    roots_reversed: list[TadNode] = []
    current_right = boundary_count - 1
    while current_right > 0:
        choice = global_choices[current_right]
        if choice == -1:
            current_right -= 1
        else:
            roots_reversed.append(nodes[(choice, current_right)])
            current_right = choice

    roots_reversed.reverse()
    LOG.debug("Selected %d root TADs", len(roots_reversed))
    return roots_reversed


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


def _exclusive_stats(
    score: MaskedBandedScore,
    start_bin: int,
    end_bin: int,
    children: list[TadNode],
) -> tuple[float, float]:
    """Return block sums and valid counts not covered by emitted children."""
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
    return total_sum - children_sum, total_count - children_count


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
        allowed_by_span.setdefault(right_index - left_index, []).append(
            (left_index, right_index)
        )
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

        exclusive_sum, exclusive_count = _exclusive_stats(
            score, start_bin, end_bin, children
        )
        if exclusive_count > 0.0:
            exclusive_mean = exclusive_sum / exclusive_count
            own_delta = (
                exclusive_mean
                - _flank_baseline(score, start_bin, end_bin)
                - penalty
            )
        else:
            exclusive_mean = 0.0
            own_delta = float("-inf")

        if exclusive_count > 0.0 and own_delta > 0.0:
            node = TadNode(
                start_bin=start_bin,
                end_bin=end_bin,
                mean=float(exclusive_mean),
                score=float(own_delta),
                children=children,
            )
            return _PartitionResult(
                score=float(best_sum + own_delta),
                node=node,
                emitted_nodes=[node],
            )
        return _PartitionResult(score=0.0, node=None, emitted_nodes=children)

    # Evaluate in increasing span order so every child result is available.
    for span in sorted(allowed_by_span):
        for left_index, right_index in allowed_by_span[span]:
            results[(left_index, right_index)] = evaluate(left_index, right_index)

    # Partition the hidden whole-chromosome root and promote its segments.
    _, root_segments = _best_partition(
        0, len(boundary_bins) - 1, predecessors, results
    )
    roots = _partition_children(root_segments, results)
    LOG.debug("Selected %d root TADs", len(roots))
    return roots
