# GrassTAD algorithm

This document describes the TAD calling algorithm implemented by GrassTAD.

GrassTAD follows the OnTAD approach: it detects candidate boundaries by sweeping
a TopDom-style block-average statistic over window sizes, pairs candidate
boundaries, and deconvolves nested TAD signals with a partition-recursion
dynamic program. The main differences from OnTAD are:

- Uninformative bins are masked consistently through boundary detection,
  domain scoring, and DP block statistics.
- Domain scoring uses a damped frequency z-score.
- Matrix storage and dynamic programming are restricted to a diagonal band to
  save memory.
- A separate flat mode reports overlapping domains without a hierarchy.

## 1. Notation and matrix representation

Let `X` be a symmetric `L x L` contact matrix for one chromosome, with bins
indexed `0, ..., L - 1`. The matrix is stored only in a diagonal band because
every score used below depends on contacts at distance at most `2 * max_size`:

- `max_size` is the maximum TAD length in bins.
- `min_size` is the minimum TAD length in bins.
- `band_width = 2 * max_size`.
- For each bin `i` and distance `d` in `0, ..., band_width`, the band stores
  `X[i, i + d]`.

If the cooler input has a balancing-weight column and balancing is enabled, the
observed count on a cell is the balanced value
`weight[i] * count[i, j] * weight[j]`. Otherwise it is the raw count.

A Hi-C map can contain bins with no information, which GrassTAD calls
**uninformative bins**. These are identified from the selected count band: a
bin is uninformative when neither its band row nor its band column contains a
finite nonzero value within the valid portion of the band. This per-bin mask is
used by boundary detection and by domain scoring. A band cell `(i, j)` is
valid for boundary block statistics and domain scoring only when both endpoint
bins `i` and `j` are informative.

Even informative bins can contain non-finite cells, for example due to
balancing. To construct the observed frequency band used by the scores,
non-finite values on diagonal `d` are replaced by the finite mean of the same
valid portion of diagonal `d`, or by zero if that diagonal has no finite value.
Sparse absent entries are real zero counts and stay zero. Only valid cells with
`i + d < L` belong to diagonal `d`; band padding beyond the chromosome is
ignored. Denote the resulting filled observed frequency band by `F`.

A candidate TAD is an interval `[a, b]` of bins inclusive, with length
`l = b - a + 1`. Boundaries `a` and `b` are boundary bins. Adjacent TADs may
share one boundary bin.

## 2. Boundary detection

This stage follows OnTAD's multiscale sweep of the TopDom-style boundary
statistic.

### 2.1 Boundary frequency matrix

Boundary block scores use the filled observed frequency band `F` from section
1. A filled value is used only when both of its endpoint bins are informative.
Cells with an uninformative endpoint bin are excluded from boundary block sums
and valid-cell counts, regardless of their filled value. Uninformative bins
are also excluded from local-minimum candidate positions, sigma estimation, and
local-minimum neighborhoods. Chromosome endpoint bins `0` and `L - 1` remain
unconditional boundary candidates.

### 2.2 Multi-scale boundary statistic

For a window of half-width `w` (`1 <= w <= max_size`) and an internal boundary
bin `i` (`1 <= i <= L - 2`), define the left and right half-widths clamped by
chromosome edges:

```text
w_L = min(i, w)
w_R = min(L - 1 - i, w)
```

Following OnTAD, the block spanning the boundary excludes the boundary bin
itself from both flanks:

```text
rows r in [i - w_L, i - 1]
cols c in [i + 1, i + w_R]
```

Truncating `w_L` and `w_R` at chromosome edges handles short edge windows. Let
`V_w(i)` be the set of valid cells `(r, c)` in this block, where a cell is
valid when both bins `r` and `c` are informative. The boundary statistic is the
mean over valid cells:

```text
S_w(i) = (sum of F[r, c] over (r, c) in V_w(i)) / |V_w(i)|
```

Cells touching an uninformative bin do not enter either the numerator or the
denominator. If `V_w(i)` is empty, `S_w(i)` is undefined (`NaN`). Small values
of `S_w(i)` indicate strong separation between the left and right flanks and
therefore candidate boundaries. Endpoint bins `0` and `L - 1` have zero
scores.

### 2.3 Local minima

For each window `w`, define the eligible internal boundary axis:

```text
B_w = [i : 1 <= i <= L - 2, bin i is informative, and S_w(i) is finite]
```

The score must be finite at that scale. A bin with an undefined score in one
scale can still be eligible in another scale. If `|B_w| < 2`, no internal
minima are found for that window. Otherwise:

```text
D_w(j) = S_w(B_w[j]) - S_w(B_w[j - 1])   for j = 1, ..., |B_w| - 1
sigma_w = sqrt(mean((D_w - mean(D_w))^2))
N_w(j) = {k : max(0, j - m) <= k <= min(|B_w| - 1, j + m)}
```

Here `m` is `--minima-rank-radius` (default `5`), the neighborhood half-width
in ranked eligible boundary positions, and `p` is `--minima-prominence`
(default `1.96`), the prominence threshold in standard deviations.

If `sigma_w == 0`, no internal minima are found for that window. Otherwise
`B_w[j]` is a local minimum when it is a strict, prominent minimum in
`N_w(j)`:

```text
1. S_w(B_w[j]) < S_w(B_w[k])   for all k in N_w(j), k != j
2. max_{k in N_w(j)} S_w(B_w[k]) - S_w(B_w[j]) >= p * sigma_w
```

An undefined score is not included in sigma or neighborhoods and cannot be a
local minimum. Chromosome endpoint bins `0` and `L - 1` are always candidate
boundaries.

### 2.4 Candidate boundary pairs

The union of local minima over all windows gives the candidate boundary set.
Endpoint bins `0` and `L - 1` are added to every scale. Let `Q` be
`--max-neighbor-rank` (default `5`). The following
greedy pre-pairing rule bounds candidate pairs per scale and prevents intervals
from jumping over many same-scale boundary minima. The rank is the position
among that scale's local minima, not a bin distance.

For each window `w` separately:

1. Sort its local minima.
2. Mark pairs of local minima whose rank difference is at most `Q`, following
   OnTAD.
3. Mark pairs from chromosome endpoint `0` to each local minimum.
4. Mark pairs from each local minimum to chromosome endpoint `L - 1`.

Endpoint pairs in steps 3 and 4 are marked independently of `Q`. Union the
marked pairs across all windows. Candidate pair construction is geometric and
does not filter by `min_size` or `max_size`. Tree-mode emission applies:

```text
min_size <= b - a + 1 <= max_size
```

Flat overlap mode explicitly filters its per-scale pairs by the same size
range before scoring.

## 3. Frequency scoring for the domain DP

OnTAD standardizes contact frequencies per genomic distance before interval
scoring. GrassTAD uses the same z-score idea, with an additive noise-variance
term and explicit uninformative-bin masking.

### 3.1 Damped frequency z-score

For each distance `d` (`0 <= d <= band_width`), compute the mean `mu_d` and
variance `var_d` over valid cells on that diagonal. A cell is valid for scoring
only when both of its endpoint bins are informative and the cell is finite. Let
`sigma_1` be the standard deviation of valid cells on distance diagonal `1`,
and let `noise_scale` be the user-configured
`--noise-scale` value (default `0.01`). Define:

```text
tau = noise_scale * sigma_1
sigma_eff(d) = sqrt(var_d + tau^2)
Z[i, i + d] = (F[i, i + d] - mu_d) / sigma_eff(d)
```

The additive variance term dampens standardization where the empirical
diagonal variance is small, especially at long distances where contacts are
sparse. If `sigma_eff(d)` is zero or non-finite, the diagonal score is zero.
`Z` is centered at zero, the neutral score.

### 3.2 Informative-bin masking

A band cell `(i, j)` is valid for domain scoring only when both bins `i` and
`j` are informative. Intervals and flanks are averaged over valid cells only,
so uninformative regions do not bias a domain spanning a gap.

If an exclusive region has no valid cells, the corresponding parent interval is
not emitted and its selected children are kept. A flank with no valid cells is
ignored. If neither flank has valid cells, the neutral baseline `0` is used.

## 4. Partition-recursion DP

This stage uses the damped frequency z-score `Z` (section 3) and a
partition-recursion DP over geometric candidate pairs.

### 4.1 Residual score

For a candidate interval `[a, b]` with length `l = b - a + 1`, its children are
formed by partitioning `[a, b]` into adjacent candidate intervals that share
boundary bins. Adjacent children may share a boundary with the parent or with
each other.

The **full block mean** `block_mean(a, b)` is the mean of `Z` over valid cells
of the block `[a, b] x [a, b]`. It is reported as `tad_mean`.

The **exclusive mean** is the mean of `Z` over valid cells of the block
`[a, b] x [a, b]`, excluding all valid cells covered by emitted child TAD
blocks. When two adjacent child blocks share a boundary bin, their single
shared diagonal cell is subtracted only once, and only when that cell is
valid. If the exclusive region has no valid cells, the interval is not
emitted.

The left flank is the `l x l` off-diagonal block immediately to the left of the
interval, clipped to the chromosome: rows `[max(0, a - l), a - 1]`, columns
`[a, b]`. The right flank is the corresponding block immediately to the right:
rows `[a, b]`, columns `[b + 1, min(L - 1, b + l)]`. Each flank mean is the
average over valid cells in that block; a flank with no valid cells is ignored.
If neither flank has valid cells, the flank baseline is the neutral value `0`.
Otherwise the flank baseline is the larger of the available left and right
flank means.

The residual score of interval `[a, b]` is:

```text
delta(a, b) = exclusive_mean(a, b) - max(left_flank_mean, right_flank_mean) - penalty
```

All means in this section are computed over valid cells only; cells involving
uninformative bins do not contribute.

### 4.2 Full score

The full score of interval `[a, b]` is its residual score plus the total score
of its selected child partition:

```text
score(a, b) = sum(child score) + delta(a, b)
```

An interval `[a, b]` is emitted as a TAD when its score is positive. Otherwise
the interval is not emitted and its emitted children are promoted to the
caller's level.

A parent with negative `delta` has a lower score than its child partition.
Replacing the parent by its child partition therefore scores better in an
enclosing partition, so partition recursion prefers the children and a weak
parent is not selected.

### 4.3 Partition DP

The partition DP evaluates each allowed interval once and chooses the child
partition with the best total subtree score. The score of the interval then
combines that child partition score with the interval's residual score.

Candidate intervals are evaluated in increasing boundary-index span so every
child interval result is available before its parent. For an allowed interval
`[a, b]`, a prefix partition DP over the candidate boundaries inside `[a, b]`
selects adjacent allowed segments maximizing total subtree score.

The interval itself is also an implicit zero-score option that selects no
children. Ties prefer the leftmost split, so when every partition scores zero,
the no-children option wins.

Intervals shorter than `min_size` or longer than `max_size` are not emitted.
Shorter intervals cannot contain emitted descendants. Longer intervals still
recurse, and their valid emitted descendants are promoted to the caller. This
allows gaps between top-level roots and inside the chromosome root.

An interval within the size range is emitted when its score is positive, with
`tad_score = score`, `tad_mean = block_mean`, and the selected partition nodes
as children. Otherwise, its emitted children are promoted to the caller's
level.

The whole chromosome `[0, L - 1]` is a hidden level-0 root. It runs the same
prefix partition DP and is never emitted. Its emitted partition segments and
the promoted descendants of non-emitting segments become the level-1 roots in
left-to-right order.

Each emitted TAD records its parent, or has no parent when it is a root.
`tad_level` is 1 for roots and increases by one for each nesting level.

## 5. Flat overlap mode

Hi-C contact maps are ensemble averages of cell populations. TADs from
different subpopulations, or domains detected at different scales, can overlap
without forming a clean nesting hierarchy. Flat overlap mode reports such
domains without a parent-child hierarchy.

### 5.1 Orientation-aware boundary clusters

Local minima across scales may contain several nearby candidates for the same
boundary. Tree mode selects an optimal subset through the partition DP, while
flat overlap mode selects domains independently at each scale. Without
consolidation, those per-scale selections produce near-duplicate overlap
domains. Removing or merging nearby boundaries would also discard genuine small
domains bounded by close minima.

Overlap mode therefore groups nearby boundary candidates into
orientation-aware boundary clusters to distinguish shifted detections of one
boundary from boundaries that delimit different domains. A boundary cluster is
a group of nearby candidate bins that are likely to represent the same
boundary. Cluster membership never removes boundaries; all local minima remain
candidates for pairing and scoring.

For each scale-local minimum bin `i` at window `w`, define upstream and
downstream diagonal block means using the same clipped widths `w_L` and `w_R`
as section 2.2:

```text
A_w(i) = mean of F over valid cells in [i - w_L, i - 1] x [i - w_L, i - 1]
B_w(i) = mean of F over valid cells in [i + 1, i + w_R] x [i + 1, i + w_R]
asymmetry_w(i) = (A_w(i) - B_w(i)) / (A_w(i) + B_w(i))
```

The boundary bin `i` is excluded from both blocks. If either block has no valid
cells or `A_w(i) + B_w(i) == 0`, the asymmetry is `0`. Positive asymmetry
indicates a closing boundary (stronger upstream domain); negative asymmetry
indicates an opening boundary (stronger downstream domain).

Let `theta` be `--overlap-orientation-threshold` (default `0.05`, finite in
`[0, 1]`). Each scale-local minimum is classified independently:

```text
closing if asymmetry_w(i) >= theta
opening if asymmetry_w(i) <= -theta
neutral otherwise
```

For each internal candidate bin that is a local minimum at one or more scales,
the per-scale labels combine into one candidate label:

- any closing and any opening labels give a **wildcard**;
- closing labels with no opening labels give **closing**;
- opening labels with no closing labels give **opening**;
- neutral labels only give a wildcard.

Wildcard therefore represents both ambiguous and undecidable orientation.

Candidate priority uses the same support and prominence definitions as local
minimum detection:

```text
support(i) = number of scales where i is a local minimum
prominence_w(i) = (max_{k in N_w(j_i)} S_w(B_w[k]) - S_w(i)) / sigma_w
max_prominence(i) = max prominence_w(i) over scales where i is a minimum
```

Here `j_i` is the rank of bin `i` in `B_w`, and `N_w(j_i)` is its rank
neighborhood in the same scale. Let `R` be `--overlap-cluster-radius` (default
`5`).

Each boundary cluster has one representative bin and a cluster orientation. A
new cluster starts neutral. When the first closing or opening candidate joins
the cluster, the cluster orientation becomes that strong orientation.

To build boundary clusters, stronger candidates establish cluster
representatives first, so weaker nearby candidates can attach to a stable
representative. Process internal candidate bins in descending support,
descending `max_prominence`, then ascending bin index. For each candidate, find
the nearest representative within `R` bins whose cluster orientation is
compatible. Assign the candidate to that cluster when one exists; otherwise
create a new cluster with the candidate as representative.

Compatibility rules:

- A closing candidate joins a closing cluster or a neutral cluster. A neutral
  cluster promoted this way becomes closing.
- An opening candidate joins an opening cluster or a neutral cluster. A
  neutral cluster promoted this way becomes opening.
- A wildcard candidate joins any cluster. Joining does not change the cluster
  orientation.

Wildcards therefore never bridge opposite strong orientations into one
cluster. With `R = 0`, every candidate bin forms its own cluster. The cluster
map is used only for overlap-domain deduplication as described in section 5.3.

### 5.2 Per-scale domain selection

For each window scale `w` in `1, ..., max_size`:

1. Use that scale's local minima plus chromosome endpoints as boundary
   candidates.
2. Use that scale's geometric boundary pairs, explicitly filtered by the size
   range.
3. Score each candidate interval independently on the damped frequency
   z-score `Z`:

```text
flat_score(a, b) = block_mean(a, b) - max(left_flank_mean, right_flank_mean) - penalty
```

   Here `block_mean(a, b)` is the mean of `Z` over valid cells in the full
   diagonal block `[a, b]`; no child blocks are excluded. Intervals with no
   valid block cells are skipped, and flanks with no valid cells are ignored.

4. Run a weighted interval-scheduling DP over that scale's sorted candidate
   boundaries that maximizes the total score of selected positive-score
   intervals, allows gaps, and allows adjacent intervals to share a boundary
   bin.

### 5.3 Cross-scale domain selection

After all scales are processed:

1. Union the selected intervals across scales.
2. Deduplicate exact `(chrom, start_bin, end_bin)` intervals, keeping the
   highest-scoring record.
3. Map each remaining domain to
   `(cluster(start_bin), cluster(end_bin))` using section 5.1.
4. Keep the highest-scoring domain for each cluster pair. Break ties by smaller
   start bin, then smaller end bin.

Chromosome endpoints are separate singleton clusters. Domains with different
endpoint cluster pairs remain in the output even when they partially overlap or
one contains the other. Every emitted domain has `parent_id = NA` and
`tad_level = 1`. Because no hierarchy is built in this mode, `tad_mean` is the
full block mean and does not exclude other domains.

## 6. Output conventions

Output columns are:

```text
chrom	start	end	start_bin	end_bin	start_bin_local	end_bin_local	tad_id	parent_id	tad_level	tad_mean	tad_score
```

- `chrom`: chromosome name.
- `start`, `end`: integer, 0-based, half-open bp coordinates; the midpoint
  conversion is described below.
- `start_bin`, `end_bin`: 0-based, inclusive global cooler bin indices.
- `start_bin_local`, `end_bin_local`: 0-based, inclusive chromosome-local bin
  indices.
- `tad_id`: unique integer across the output.
- `parent_id`: parent `tad_id` in tree mode; `NA` for roots and in overlap mode.
- `tad_level`: 1 for roots; increases by one per nesting level.
- `tad_mean`: full block mean damped frequency z-score over valid cells.
- `tad_score`: interval score in frequency z-score units.

Using full bin boundaries would make adjacent domains that share a boundary
bin appear to overlap; that is a coordinate artifact, not a biological overlap.
GrassTAD therefore uses boundary-bin midpoints. Adding the chromosome bin
offset to local bin indices gives global cooler bin indices. Local indices are
reported separately because the midpoint `start` and the chromosome-end clamp
on `end` prevent reliable reconstruction from bp coordinates. For an interior
domain with inclusive local bins `[a, b]`:

```text
start = floor((a + 0.5) * resolution)
end   = floor((b + 0.5) * resolution)
```

If the domain starts at the first bin (`a == 0`), set `start = 0`. If it ends
at the last bin (`b == L - 1`), set `end = chrom_length`. Adjacent
shared-boundary domains then meet without overlapping, while nested TADs and
true overlaps in flat overlap mode still overlap as intended.

## 7. Complexity

Per chromosome:

- The banded matrix, masked value and validity prefixes for boundary detection
  and DP, and their partial-sum bands require `O(L * max_size)` memory.
- Boundary statistics require `O(L * max_size)` block queries.
- Boundary orientation queries use the same diagonal-block prefix sums in
  `O(1)` time per local minimum.
- Candidate clustering checks at most `2R + 1` nearby representative bins per
  candidate, taking `O(K * R)` time for `K` candidate bins and cluster radius
  `R`.
- Overlap domain deduplication takes linear time in the selected domains plus
  sorting.
- Candidate-pair construction marks at most `O(Q * sum_w |B_w|)` pairs plus
  endpoint pairs, where `B_w` is the scale-`w` boundary list and `Q` is the
  maximum neighbor rank.
- The dynamic programming is restricted to allowed candidate pairs and maximum
  interval length, avoiding dense `L x L` scoring tables.
