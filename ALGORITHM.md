# GrassTAD algorithm

This document describes the TAD calling algorithm implemented by GrassTAD.

GrassTAD follows the OnTAD approach: it detects candidate boundaries by sweeping
a TopDom-style block-average statistic over window sizes, pairs candidate
boundaries with dynamic programming, and deconvolves nested TAD signals. The
main differences from OnTAD are:

- Nearby boundary minima are merged across scales before candidate boundaries
  are paired.
- DP scoring uses a log2(O/E) transformed contact matrix with defined
  missing-value behavior.
- A parent TAD is accepted based on its own exclusive score, not on a total
  score that includes its children.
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

A candidate TAD is an interval `[a, b]` of bins inclusive, with length
`l = b - a + 1`. Boundaries `a` and `b` are boundary bins. Adjacent TADs may
share one boundary bin.

## 2. Distance normalization and log-transform

### 2.1 Balanced counts

If the cooler input has a balancing-weight column and balancing is enabled, the
observed count `obs[i, j]` is the balanced value
`weight[i] * count[i, j] * weight[j]`. Otherwise `obs[i, j]` is the raw count. A
missing balanced value is treated as missing data.

### 2.2 Expected contact frequency P(s)

For each genomic distance `d = j - i`, the expected contact frequency `E[d]`
is the average of the observed values on diagonal `d`. For cooler input it is
computed with the same diagonal-average definition as `cooltools`
`expected_cis`:

- Expected values are calculated per chromosome.
- The diagonal is included.
- Values are smoothed over distance. When smoothing leaves a distance
  undefined, the unsmoothed diagonal average is used.

Let `W[d]` be the number of valid entries used for diagonal `d`. Then

```text
E[d] = sum_{i} obs[i, i + d] / W[d]
```

where `obs` is the chosen observed matrix: balanced counts when balancing is
enabled, raw counts otherwise. If `E[d]` is zero, NaN, or unavailable, the
normalized value at that distance is neutral zero.

### 2.3 Pseudocount and log2(O/E)

Let `alpha` be the pseudocount. By default `alpha` is the 0.1% quantile of
positive finite counts across the selected input bands. A user-supplied
pseudocount overrides it. If no positive count exists, `alpha = 1`.

For each valid observed value:

```text
Y[i, j] = log2((obs[i, j] + alpha) / (E[j - i] + alpha))
```

Missing balanced values map to `Y[i, j] = 0`, the neutral value corresponding
to `O/E = 1`. Absent sparse entries are real zero counts and use the same
formula with `obs[i, j] = 0`.

## 3. Boundary detection

This stage follows OnTAD's multiscale sweep of the TopDom-style boundary
statistic.

### 3.1 Boundary frequency matrix

Let `F` be the selected observed count matrix: balanced counts when balancing
is enabled, raw counts otherwise. A non-finite balanced value on diagonal `d`
is replaced by the mean of the finite values on the same valid portion of
diagonal `d`. If a diagonal has no finite value, its missing values become `0`.
Sparse absent entries are real zero counts and stay zero. Only valid cells
with `i + d < L` belong to diagonal `d`; band padding beyond the chromosome is
ignored.

Before missing-value filling, identify uninformative bins from the selected
count band. A bin is uninformative when neither its band row nor its band
column contains a finite nonzero value within the valid portion of the band.
Such bins are excluded from boundary-candidate detection and from boundary
statistics. Chromosome endpoint bins `0` and `L - 1` remain unconditional
boundary candidates.

The log2(O/E) matrix `Y` from section 2 is used by the subsequent DP (sections
4 and 5).

### 3.2 Multi-scale boundary statistic

For a window of half-width `w` (`1 <= w <= max_size`) and an internal boundary
bin `i` (`1 <= i <= L - 2`), define the left and right half-widths clamped by
chromosome edges:

```text
w_L = min(i, w)
w_R = min(L - 1 - i, w)
```

The boundary statistic is the average of the block spanning the boundary,
excluding the boundary bin itself from both flanks:

```text
S_w(i) = mean of F[r, c]
         for r in [i - w_L, i - 1]
         and c in [i + 1, i + w_R]
```

The block is divided by its actual area `w_L * w_R`. Truncating `w_L` and
`w_R` at chromosome edges handles short edge windows. Small values of
`S_w(i)` indicate strong separation between the left and right flanks and
therefore candidate boundaries. Endpoint bins `0` and `L - 1` have zero
scores.

### 3.3 Local minima

When every bin is informative, the candidate boundary axis contains all
internal bins `1 <= i <= L - 2`. Define the neighborhood around `i` with
half-width `lsize` as:

```text
N(i) = {k : max(1, i - lsize) <= k <= min(L - 2, i + lsize)}
```

A boundary `i` is a local minimum when it is a strict, prominent minimum in
`N(i)`:

```text
1. S_w(i) < S_w(k)   for all k in N(i), k != i
2. max_{k in N(i)} S_w(k) - S_w(i) >= ldiff * sigma_w
```

Here `sigma_w` is the standard deviation of the first differences
`D_w(i) = S_w(i + 1) - S_w(i)` along the internal boundary axis. If
`sigma_w == 0`, no internal minima are found for that window.

Uninformative bins are excluded as candidate positions from the boundary
axis: they are not included when estimating `sigma_w` and cannot be local
minima. Their contacts still enter `S_w` at other bins as ordinary matrix
entries. Precisely, let

```text
B = [i : 1 <= i <= L - 2 and bin i is informative]
```

If `|B| < 2`, no internal minima are found. Otherwise, for each window `w`:

```text
D_w(j) = S_w(B[j]) - S_w(B[j - 1])   for j = 1, ..., |B| - 1
sigma_w = sqrt(mean((D_w - mean(D_w))^2))
N(j) = {k : max(0, j - lsize) <= k <= min(|B| - 1, j + lsize)}
```

and `B[j]` is a local minimum when:

```text
1. S_w(B[j]) < S_w(B[k])   for all k in N(j), k != j
2. max_{k in N(j)} S_w(B[k]) - S_w(B[j]) >= ldiff * sigma_w
```

Chromosome endpoint bins `0` and `L - 1` are always candidate boundaries.

### 3.4 Cross-scale boundary merging

Nearby boundary minima from different scales are merged into representatives
before candidate-pair construction. Merging uses the same eligible boundary
list `B` and scale standard deviations `sigma_w` as local-minimum detection.

For each unique internal bin that is a minimum at one or more scales:

```text
support(i) = number of scales where i is a local minimum
prominence_w(i) = (max_{k in N(j_i)} S_w(B[k]) - S_w(i)) / sigma_w
max_prominence(i) = max prominence_w(i) over scales where i is a minimum
```

Here `j_i` is the rank of bin `i` in `B`, and `N(j_i)` is its rank
neighborhood.

Candidates are ordered by descending `support`, then descending
`max_prominence`, then ascending bin index. Walking this order, a candidate is
suppressed when it is within merge radius `R` bins of an already selected
representative; otherwise it is selected. Suppressed minima transfer their
flags to the nearest selected representative, with ties favoring the
higher-priority representative. The suppressed bin's own flags are cleared.
The default radius is `R = 5`; `R = 0` disables merging.

Merging is cross-scale, so a boundary supported by several scales can replace
nearby one-scale minima. With `lsize = 5` and `R = 5`, selected representative
bins are at least 6 bins apart, matching OnTAD's within-scale minimum spacing.

### 3.5 Candidate boundary pairs

The union of merged local minima over all windows gives the candidate boundary
set. Endpoint bins `0` and `L - 1` are added to every scale. For each window
`w` separately:

1. Sort its local minima.
2. Mark pairs of local minima whose rank difference is at most 5, following
   OnTAD.
3. Mark pairs from chromosome endpoint `0` to each local minimum.
4. Mark pairs from each local minimum to chromosome endpoint `L - 1`.

Union the marked pairs across all windows. A pair `(a, b)` is an allowed TAD
interval when:

```text
min_size <= b - a + 1 <= max_size
```

## 4. Forest DP and boundary pairing

This stage follows OnTAD's interval scoring and dynamic programming on the
log2(O/E) matrix `Y`, with one change in parent acceptance: the parent
threshold uses the parent's own score instead of a total score that includes
child scores.

### 4.1 Exclusive mean and interval score

For an allowed interval `[a, b]` with length `l = b - a + 1`, let its child
forest be a set of selected TADs contained in `[a, b]`. Children may share a
boundary with the parent or with each other.

The **exclusive mean** is the mean of `Y` over the block `[a, b] x [a, b]`,
excluding all cells covered by selected child TAD blocks. When two adjacent
child blocks share a boundary bin, their single shared diagonal cell is
subtracted only once.

The left flank is the `l x l` off-diagonal block immediately to the left of the
interval, clipped to the chromosome: rows `[max(0, a - l), a - 1]`, columns
`[a, b]`. The right flank is the corresponding block immediately to the right:
rows `[a, b]`, columns `[b + 1, min(L - 1, b + l)]`. Each flank mean is the
average over the existing cells in that block. If neither flank exists, the
flank baseline is the neutral value `0`. Otherwise the flank baseline is the
larger of the available left and right flank means.

The own score of interval `[a, b]` is:

```text
own_delta(a, b) = exclusive_mean(a, b) - max(left_flank_mean, right_flank_mean) - penalty
```

### 4.2 Own-score threshold for weak parents

OnTAD emits a parent when its total score, including descendant scores, is
positive. This allows strong children to carry a weak parent whose inter-child
contacts are not enriched relative to the flanking regions.

Here the parent decision uses only `own_delta`, which measures the parent's
residual contacts after child blocks are removed against the flanking regions.
An interval `[a, b]` is emitted as a TAD only when `own_delta(a, b) > 0`.
Otherwise the interval is not emitted and its selected children are promoted
to the caller's level. Strong children therefore cannot carry a weak parent.

The total score used for optimization is retained, but it is never used to
decide whether a parent interval is emitted.

### 4.3 Dynamic programming

This is the standard interval-scheduling dynamic program over candidate
intervals, augmented with nested child selection. For allowed intervals in
increasing order of length:

1. Select the child forest inside `[a, b]` using smaller allowed intervals,
   allowing gaps and shared boundary bins.
2. Compute the **exclusive mean** by subtracting the union of selected child
   blocks.
3. Compute the flank baseline and `own_delta`.
4. Store the child selection and:
   - if `own_delta > 0`, emit `[a, b]` and set `tad_score = own_delta`,
     `tad_mean = exclusive_mean`;
   - otherwise keep the child selection as the forest for this interval.

Only valid intervals within the size limit are stored. The hierarchy is the
nested forest of emitted intervals. Each emitted TAD records its parent, or has
no parent when it is a root. `tad_level` is 1 for roots and increases by one for
each nesting level.

## 5. Flat overlap mode

Hi-C contact maps are ensemble averages of cell populations. TADs from
different subpopulations, or domains detected at different scales, can overlap
without forming a clean nesting hierarchy. Flat overlap mode reports such
domains without a parent-child hierarchy.

For each window scale `w` in `1, ..., max_size`:

1. Use that scale's merged local minima plus chromosome endpoints as boundary
   candidates.
2. Use that scale's marked boundary pairs, filtered by the size range.
3. Score each candidate interval independently on the log2(O/E) matrix `Y`:

```text
flat_score(a, b) = block_mean(a, b) - max(left_flank_mean, right_flank_mean) - penalty
```

   Here `block_mean(a, b)` is the mean of `Y` over the full diagonal block
   `[a, b]`; no child blocks are excluded.

4. Run a flat segmentation DP over that scale's candidate boundaries that
   selects positive-score domains in increasing order, allows gaps, and allows
   adjacent domains to share a boundary bin.

Union the selected intervals across all scales and deduplicate exact
`(chrom, start_bin, end_bin)` intervals by keeping the highest-scoring record.
Partial overlaps and containment are retained. Every emitted domain has
`parent_id = NA` and `tad_level = 1`. Because no hierarchy is built in this
mode, `tad_mean` is the full block mean and does not exclude other domains.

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
- `tad_mean`: exclusive mean log2(O/E); full block mean in overlap mode.
- `tad_score`: own score from the threshold rule; independent interval score in
  overlap mode.

Using full bin boundaries would make adjacent domains that share a boundary
bin appear to overlap; that is a coordinate artifact, not a biological overlap.
GrassTAD therefore uses boundary-bin midpoints. Adding the chromosome offset to local bin indices
with chromosome offsets gives global cooler bin indices. Local indices are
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

The banded matrix and banded prefix sums require `O(L * max_size)` memory.
Boundary statistics require `O(L * max_size)` block queries. The dynamic
programming is restricted to allowed candidate pairs and maximum interval
length, avoiding dense `L x L` scoring tables.
