# Inside the CUDA kernels

Our kernels turn a polynomial multiplication into small, independent pieces
of exact modular arithmetic. The main design choice is to **load a group of
values into shared memory and run several NTT stages before writing it back**.
This reduces repeated visits to the GPU's main memory.

This guide follows **N = 65,536** and the default `group_twiddle_ct` schedule.
It explains the implementation in the linked source, rather than a proposed
replacement. Read [NTT and butterflies](butterfly-explained.html) first if the
transform is new to you. The [thread explorer](ntt-65536-work-distribution.html)
lets you inspect the addresses used below.

## What the kernels must preserve

A coefficient array represents a polynomial in the ring modulo `x^N + 1`
and a prime `q`. Reducing by `x^N + 1` means `x^N = -1`: high-degree terms
wrap around with a minus sign. This is **negacyclic** multiplication.

The forward NTT changes natural-order coefficients into evaluations in
**bit-reversed order**. For a 16-bit position, reverse its bits to find the
corresponding evaluation index. Two transformed inputs share that order,
so their matching values can be multiplied without an extra permutation.
The inverse returns natural-order coefficients.

Every stored number is a **canonical residue**, an integer from `0` through
`q - 1`. Matching OpenFHE means matching these integers and their array
positions exactly; a numerically close result is insufficient.

**Read the code:** [public contract](../include/ntt/cuda_ntt.hpp),
[parameter and residue validation](../include/ntt/cuda_validation.hpp),
[OpenFHE representation](openfhe-representation-contract.md).

## What is stored in memory

CKKS uses several primes to represent large coefficients. Each prime gets
one copy of the polynomial's remainders, called a **tower**. A flat array
places all values for tower 0 first, followed by tower 1, and so on:

```text
values[k * N + i] = position i in prime tower k
```

Each value occupies eight bytes, even when its prime uses fewer than 64 bits.
One 65,536-value tower therefore uses `65,536 × 8 = 524,288` bytes, or
**512 KiB**. Three towers use **1.5 MiB per polynomial**. This counts the
data array, not parameters, extra operands or temporary buffers.

For each tower, setup uploads a forward twiddle table, an inverse table,
the prime and `N^-1 mod q`. A **twiddle** is a fixed modular multiplier used
by a butterfly. Each table has `N + 1` entries; together, these parameters
occupy `8 × [2(N + 1) + 2] = 1,048,608` bytes per tower. They are allocated
in device global memory, not CUDA's special `__constant__` memory.

The synchronous wrapper also owns two operand buffers. The resident API
allocates buffers for its operation chain and keeps their lifetimes separate
from the parameter tables. In one CUDA context, overlapping sessions can
share one upload when their ordered primes, roots, dimension and table
layout match. The default path releases the tables after the last lease.
An experimental cache can keep idle tables for the next session and evict
the least recently used ones when space is needed. This policy still
needs native testing.

**Read the code:** [setup and buffer layout](../src/cuda/ntt_kernels.cu#L255),
[resident parameter storage](../src/cuda/resident_adapter.inc#L146).

## Why the forward NTT uses two passes

A 65,536-point radix-2 NTT has **16 stages**. The forward pair distance halves
at each stage: `32,768, 16,384, …, 2, 1`. Think of the array as 256 rows
and 256 columns, where position `i = row × 256 + column`.

The first eight stages pair values in the **same column**. The last eight
pair values in the **same row**. Each pass assigns one column or row to a
block, a cooperating team of 256 GPU threads. A block uses a small shared
array, accessible to that block's threads, to hold its working values.

<figure style="margin:24px 0">
<div class="site-table-scroll" role="region" aria-label="Scrollable forward NTT memory diagram" tabindex="0">
<svg data-kernel-flow viewBox="0 0 636 180" role="img" aria-labelledby="kernel-flow-title kernel-flow-description" style="display:block;width:100%;min-width:636px;height:auto">
<title id="kernel-flow-title">One forward NTT inside GPU memory</title>
<desc id="kernel-flow-description">Global coefficients enter a column pass with eight shared-memory stages, return to a global intermediate array, enter a row pass with eight stages, and finish as bit-reversed evaluations.</desc>
<defs><marker id="kernel-flow-tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="#1f5d3e"/></marker></defs>
<g stroke="#1f5d3e" stroke-width="2" fill="none" marker-end="url(#kernel-flow-tip)"><path d="M122 84 H134"/><path d="M248 84 H260"/><path d="M374 84 H386"/><path d="M500 84 H512"/></g>
<g stroke="#1f5d3e" fill="#e3d4b3"><rect x="10" y="34" width="112" height="100" rx="5"/><rect x="262" y="34" width="112" height="100" rx="5"/><rect x="514" y="34" width="112" height="100" rx="5"/></g>
<g stroke="#1f5d3e" fill="#e0e7d4"><rect x="136" y="34" width="112" height="100" rx="5"/><rect x="388" y="34" width="112" height="100" rx="5"/></g>
<g fill="#2b1d10" font-family="Space Grotesk, sans-serif" font-size="16" text-anchor="middle">
<text x="66" y="62">Coefficients</text><text x="66" y="87">Global array</text><text x="66" y="113">512 KiB</text>
<text x="192" y="62">Column pass</text><text x="192" y="87">Stages 1–8</text><text x="192" y="113">2 KiB / block</text>
<text x="318" y="62">Intermediate</text><text x="318" y="87">Global array</text><text x="318" y="113">512 KiB</text>
<text x="444" y="62">Row pass</text><text x="444" y="87">Stages 9–16</text><text x="444" y="113">2 KiB / block</text>
<text x="570" y="62">Evaluations</text><text x="570" y="87">Global array</text><text x="570" y="113">512 KiB</text>
</g></svg>
</div>
<figcaption>One tower, one forward transform. The global arrays show successive states of the same in-place buffer, not three allocations. Scroll sideways to read the whole diagram on a phone.</figcaption>
</figure>

### Column pass: handle distant pairs

`forward_strided_group_kernel` gathers column `c` into shared memory:

```text
shared[r] = values[k * N + c + 256 * r]
```

For column 0, those positions are `0, 256, 512, …, 65,280`. The local pair
distance goes from 128 down to 1; multiplying by the global stride of 256
gives distances 32,768 down to 256. After all eight stages, the block writes
the column back to the same global positions.

This gather is **strided**: adjacent threads initially access addresses
2,048 bytes apart. It does not make those accesses contiguous. The benefit
is reusing the gathered values for eight stages before scattering them.

### Row pass: handle nearby pairs

`forward_contiguous_tile_kernel` loads row `r`:

```text
shared[c] = values[k * N + 256 * r + c]
```

Adjacent threads now load adjacent eight-byte words, a layout that lets
the GPU combine nearby accesses. Local distances 128 down to 1 are also
the global distances. The block writes the row back after eight stages.
There is no physical matrix transpose between passes.

**Read the code:** [column kernel](../src/cuda/ntt_kernels.cu#L102),
[row kernel](../src/cuda/ntt_kernels.cu#L168),
[launch sequence](../src/cuda/ntt_kernels.cu#L286).

## How a thread finds its butterfly

Each NTT pass launches a grid of **256 blocks per tower**, with 256 threads
per block and 256 shared values, or **2 KiB of shared value storage per
block**. `blockIdx.x` selects the column or row; `blockIdx.y` selects the
prime tower. With three towers, each pass has `256 × 3 = 768` blocks.
This is a launch count, not a claim that all blocks run simultaneously.

There are 128 butterflies per block at each stage. Threads 0–127 each
handle one pair. Threads 128–255 still help load and store values and
must reach every barrier. A barrier makes the block wait until all its
threads have finished that stage's writes.

For local pair distance `d`, the stage helper assigns thread `p`:

```text
group = floor(p / d)
upper = p + group * d
lower = upper + d
global position = origin + stride * local position
```

Columns use `origin = column` and `stride = 256`. Rows use
`origin = row × 256` and `stride = 1`.

| Worked case | Global positions | Twiddle-table entry |
|---|---|---|
| Stage 1, column 0, thread 0 | 0 and 32,768 | `T[1]` |
| Stage 9, row 0, thread 0 | 0 and 128 | `T[256]` |
| Stage 9, row 1, thread 0 | 256 and 384 | `T[257]` |

Pairs are disjoint within one stage, so threads do not write each other's
outputs. `__syncthreads()` follows the initial load and every stage. The
second kernel begins after the first in the same stream, giving a boundary
across blocks. A block barrier alone cannot coordinate different blocks.

**Read the code:** [shared stage helper](../include/ntt/transform_stage.hpp#L53),
[address explorer](ntt-65536-work-distribution.html).

## Butterfly equations and the negacyclic invariant

The default forward butterfly reads two current values `u` and `v` and a
group twiddle `w`. All arithmetic uses that tower's prime:

```text
t = (w * v) mod q
upper output = (u + t) mod q
lower output = (u - t) mod q
```

The shared multiplication produces both outputs. To see why this preserves
the polynomial calculation, write the current group as
`P(x) = U(x) + x^D V(x)`, where U and V have degree below D.
Splitting its quotient gives:

```text
x^(2D) - w^2 = (x^D - w)(x^D + w)
P(x) mod (x^D - w) = U(x) + w V(x)
P(x) mod (x^D + w) = U(x) - w V(x)
```

A butterfly computes the matching coefficient of those two remainders.
At the first stage, `2D = N` and `w^2 = -1`, so the parent divisor is
exactly `x^N + 1`. Later stages split each resulting remainder again.
At `D = 1`, each remainder is a constant: one polynomial evaluation.
After the first stage, `u` and `v` are therefore partial remainder values,
not untouched original coefficients.

The [twiddle builder](../include/ntt/transform_stage.hpp#L21) stores
`T[j] = psi^bit_reverse(j, 16) mod q`, where `psi` has order `2N`.
For global pair distance `D`, let `m = N / (2D)` and let `g` be the
global group number. Every pair in that group uses `T[m + g]`.
For example, stage 1 uses `T[1] = psi^32,768`; squaring it gives `-1`.
The global group calculation is why different rows can need different
twiddles even when they use the same local pair distance.

The older `legacy_dif` build uses different stage equations and twiddle
placement, behind the same two-pass launcher. The compile-time
`NTT_CUDA_LEGACY_BUTTERFLY` option selects it. Do not mix one schedule's
tables with the other's helper. Native tests compare each build's final
arrays with the same reference.

**Read the code:** [default and legacy selection](../include/ntt/transform_stage.hpp),
[legacy stage bodies](../include/ntt/dev_core.hpp).

## How the inverse restores coefficients

The inverse runs the passes in reverse: row stages first, column stages
second. Pair distances grow instead of shrinking. With the inverse
twiddle, the local butterfly is:

```text
upper output = (a + b) mod q
lower output = ((a - b) * w_inverse) mod q
```

Adding and subtracting the forward outputs introduces a factor of two.
The implementation does not divide by two at each stage. Across 16 stages
the accumulated factor is `2^16 = N`, so a separate
`inverse_scale_kernel` multiplies every value by `N^-1 mod q` once.

For N=65,536, a forward NTT uses **two kernel launches**. An inverse uses
**three**, including scaling. The final scaling has not been fused into
the preceding pass. The result is a natural-order coefficient array.

**Read the code:** [inverse row pass](../src/cuda/ntt_kernels.cu#L194),
[inverse column pass](../src/cuda/ntt_kernels.cu#L133),
[scaling kernel](../src/cuda/ntt_kernels.cu#L237).

## Modular arithmetic and its current cost

A 60-bit remainder fits in a 64-bit word, but multiplying two such values
can need 120 bits. The default NTT calls `mul_mod`, which calculates a
128-bit product and remainder. This preserves the full integer product;
floating-point multiplication would not provide that guarantee.

GPU lowering of that remainder can involve an emulated instruction sequence.
The presence of a GPU does not make this arithmetic cheap. Addition and
subtraction keep results in `[0, q)`, allowing every subsequent butterfly
to rely on the same bounds. Preflight requires prime `q < 2^63`, a valid
primitive `2N`-th root and checked array sizes before allocation.

The default forward transform performs `N / 2 = 32,768` butterflies per
stage, each with one twiddle multiplication. Sixteen stages give **524,288
twiddle multiplications per tower**, excluding table construction. This
helps explain why modular multiplication is worth profiling even after
the memory passes have been combined.

There are faster arithmetic experiments, but their use is specific:

| Path | What the current code uses |
|---|---|
| Default NTT, pointwise product and inverse scaling | Reference `mul_mod` with a 128-bit product and remainder |
| Basis conversion's fixed inverse multiplier | Shoup multiplication with a precomputed quotient |
| Other basis-conversion products and Hybrid accumulations | Reference `mul_mod` |
| Barrett candidate | Separate primitive tests; not selected by timed NTT dispatch |

**Read the code:** [reference arithmetic](../include/ntt/mod_arith.hpp),
[Shoup helper](../include/ntt/shoup.hpp),
[Barrett candidate](../include/ntt/barrett.hpp),
[native primitive tests](../tests/basis_cuda.cu).

## Pointwise multiplication and a complete product

The pointwise kernel needs no butterfly communication. Thread `index`
updates one value, finds its tower with `index / N`, and uses that tower's
prime. A bounds check handles the end of the flat array. There is no
shared array or block barrier in this kernel.

For three towers, the flat array has 196,608 values. With 256 threads per
block, this takes **768 blocks**. Towers never multiply into each other.
The inverse-scaling kernel uses the same flat mapping.

A complete product follows this sequence:

```text
upload A and B
forward(A): column pass, row pass
forward(B): column pass, row pass
pointwise(A, B)
inverse(A): row pass, column pass, scale
download A
```

That is **eight kernel launches** at N=65,536. The public `multiply` call
combines the operation chain and avoids intermediate CPU round trips; it
does not fuse all eight launches into one kernel. The resident API reuses
the same launch helpers on its owned stream, allowing callers to keep
arrays on the device across more operations. The two forward transforms
are ordered on that stream, not launched concurrently on separate streams.

**Read the code:** [pointwise kernel](../src/cuda/ntt_kernels.cu#L221),
[public multiply](../src/cuda/ntt_kernels.cu#L456),
[resident driver](../src/cuda/resident_adapter.inc#L274).

## Basis conversion and Hybrid kernels

The resident adapter adds kernels for changing the prime basis and for
key switching. These compose with the NTT; they are not additional NTT
stages.

**Basis conversion** (`resident_basis_kernel`). One thread produces one coefficient in one target
tower. It loops over the source towers, scales each source residue by a
precomputed inverse, multiplies by the source-basis contribution under the
target prime, and adds modulo that target. This matches the pinned
OpenFHE *approximate CRT* formula. Here “approximate” names a particular
CRT lift; the implementation still uses exact integer residues and checks
the exact arrays expected by that formula. It does not compute a generic
exact CRT conversion by reconstructing a huge integer first.

**ModDown correction** (`resident_correction_kernel`). Another independent-output kernel computes
`(left - right) × inverse_scale mod q` using prepacked per-tower constants.
The runtime arranges the surrounding transforms, basis switch and scaling
to implement the full operation; the correction kernel alone is not ModDown.

**Hybrid multiply-accumulate** (`resident_hybrid_mac_kernel`). One thread reads a prepared digit value and
the two matching evaluation-key values. It updates the two ciphertext
accumulators with `digit × key mod q`. The first digit initializes the
accumulators; later digits add contributions. No inter-thread reduction
or atomic update is needed for this output ownership scheme.

**Rotation** (`resident_hybrid_rotate_kernel`). One thread gathers the source evaluation corresponding to its
destination after the automorphism `x -> x^g`. The source-index helper
accounts for bit-reversed ordering. For active Q towers, the `b` component
also adds the scaled `c0` term; the special P towers have a zero residue
for that term. A CKKS rotation therefore involves key switching and a
permutation, rather than simply moving array entries by a fixed offset.

**Read the code:** [four resident kernel bodies](../src/cuda/resident_adapter.inc#L66),
[basis formula](../include/ntt/basis_conversion.hpp#L16),
[correction, accumulation and rotation helpers](../include/ntt/resident_conversion.hpp),
[OpenFHE operation graph](openfhe-hybrid-operation-graph.md).

## What this design saves, and what needs measurement

Counting only useful reads and writes of the value array, one tower's
forward transform has this traffic:

| Design | Value-array traffic at N=65,536 |
|---|---|
| Write global memory after each of 16 stages | `16 × 2 × N × 8` = 16 MiB |
| Current two shared-memory passes | `2 × 2 × N × 8` = 2 MiB |

The factor of two in each formula is one read and one write. The comparison
excludes twiddle loads, shared-memory traffic, transfers, caching and
hardware transaction sizes. **Eight times fewer useful value-array bytes
does not establish an eight-times speedup.** Strided gathers, modular
multiplication, inactive arithmetic lanes, synchronization and host-facing
work can still limit performance. Shared-memory bank conflicts and achieved
occupancy need measurement; a 2 KiB shared tile alone does not establish either.

Host-wall timing of a public call includes uploads, downloads and wrapper
work. Device-event timing measures a different, resident interval. Neither
is interchangeable with a complete application benchmark. The
[results page](paired-ntt-native-analysis.md) keeps those boundaries explicit.

The December 5 RTX 4080 SUPER baseline tested revision `af28e38` on both
schedules. Native OpenFHE comparisons and all 56 sanitizer commands passed.
Nsight Systems captured the timeline. Nsight Compute could not read the
hardware counters, so the main bottleneck remains open.

## Follow the code and tests

Start with the [public interface](../include/ntt/cuda_ntt.hpp), then read the
[launch helpers](../src/cuda/ntt_kernels.cu#L286), the
[shared butterfly stage](../include/ntt/transform_stage.hpp), and the
[resident adapter](../src/cuda/resident_adapter.inc). These links point to
the source revision used to build this page, so the explanation and code
can be reviewed together.

The [CPU schedule simulator](../src/device_sim.cpp) checks the indexing
and stages without a GPU. Native [OpenFHE comparisons](../tests/cuda_openfhe_tests.cpp)
and [Hybrid checks](../tests/openfhe_hybrid_tests.cpp) exercise the CUDA
path on hardware. CPU simulation and compilation do not replace those runs.
Use the [rental procedure](next-gpu-rental.md) to batch correctness,
sanitizers, timing and profiling together.
