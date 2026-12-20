# Bundle the next GPU session

Use one prepared session to check answers, collect timings and export evidence.
Run standalone CPU checks, input preparation and analysis off the rental.
Build on compatible Linux before renting when possible.
The primary target is **RTX 4080 SUPER**. A standard RTX 4080 is also supported;
record its results separately.

| Evidence | Current scope |
|---|---|
| November 24 Ada run | NTT, resident conversion and reference replay passed native checks; CUDA/NVTX tracing worked |
| December 1 RTX 4080 run | Frozen `cd3b2f2` passed native NTT, conversion and Hybrid on both schedules, all sanitizer checks, and paired rotation timing |
| December 5 RTX 4080 SUPER | Both schedules passed the D11–D13 baseline on `af28e38`, including 56 sanitizer commands in total |
| December 9 RTX 4080 SUPER | Overlapping sessions shared one upload on each schedule at `d0f0554` |
| D14/P2 | The two December SUPER runs captured CUDA/NVTX traces but returned `ERR_NVGPUCTRPERM` for counters. The bottleneck decision remains open |

See the [paired results](paired-ntt-native-analysis.md) for the scope of each
measurement. The [November 29 handoff](journal/2026-11-29.md) belongs to the
December 1 RTX 4080 run. Prepare a fresh handoff from the revision under test
for the next rental. Confirm counter access with the provider first, then
verify it on that exact instance.

## Commands to prepare before provisioning

On a CPU machine, build the pinned OpenFHE tests, generate all eight
vector/reference sets, and prepare the rotation fixture:

```sh
bash scripts/openfhe_setup.sh
python3 scripts/benchmark_batch.py build/prepared-vectors \
  --dimensions 4096 65536 --towers 3 40 --prime-bits 30 60 \
  --conversion-bench build/openfhe-compat/ntt-build/ntt_resident_conversion_bench_host
build/openfhe-compat/ntt-build/ntt_openfhe_hybrid \
  --prepare-rotation build/rotation-benchmark-input.bin
```

Use fresh output paths. The vector and reference manifests record hashes.
Conversion benchmarks and their sanitizer smoke reuse those exact OpenFHE
arrays; standalone correctness tests also calculate references during their
run. The rotation fixture contains fixed test ciphertexts, evaluation keys
and expected outputs. Keep all of these files together.

Build CUDA and pinned OpenFHE on a compatible Linux CPU host before the paid
session when possible:

```sh
python3 scripts/gpu_rental_batch.py --mode offline --target rtx-4080-super \
  --cuda-root /path/to/cuda --openfhe-prefix /path/to/openfhe \
  --build-dir build/rental-offline --output-dir bench-results-rental-offline \
  --budget-minutes 120
```

`OFFLINE_READY` means compilation and host checks passed, with no GPU
execution. The default target is RTX 4080 SUPER (`sm_89`). Use
`--target rtx-4080` for the standard RTX 4080, or select another model explicitly.
The normal batch uses fresh builds. Advanced reuse of verified binaries belongs
to the [direct collector](offline-test-tooling.md#reuse-verified-offline-builds).

### Compare individual and hoisted CKKS rotations

The fixture covers N=65,536 with five and three active Q towers and shifts
`[1, -1, 2, -2]`. The runner compares four independent adapter calls with one
batch that reuses digit preparation. Each level uses two warmup pairs and
ten measured pairs, alternating which path runs first.

Timings include session setup, input/key transfers, computation and output
restoration. Correctness comparisons run outside the timer. The archive
retains raw pairs, the fixture hash and median paired speedup. Only CUDA
records count as native performance evidence.

### Measure the complete Hybrid key switch

Generate the fixture locally with the pinned OpenFHE host build:

```sh
build/openfhe-compat/ntt-build/ntt_openfhe_hybrid \
  --prepare-keyswitch build/keyswitch-benchmark-input.bin
```

Pass `--keyswitch-fixture build/keyswitch-benchmark-input.bin` to the
handoff's `create` command. The restored plan adds this benchmark after
native checks. The fixture contains ciphertexts, an evaluation key and
reference outputs. Key generation and reference computation run locally.

The batch records two warmups and ten CUDA wall-time samples at each of
five and three active Q towers, at N=65,536. The timer includes the
adapter's validation, packing, session setup, key and input uploads, the
Hybrid calculation, and result import. Each sample opens a new session.
With the resident host table cache enabled, warmups can populate the CPU
twiddle tables for later samples. Each measured call still allocates and
uploads its device tables and key. Use the source revision to distinguish
these measurements from earlier builds that pack host tables every time.
Cloning the input and checking exact ciphertext equality are outside
the timer. Raw samples and median latency describe the current full call.
Persistent-key warm timing remains a separate measurement.

## Run the queue as one batch

### Freeze the source and prepared inputs

Commit source changes, then create a handoff from that clean revision:

```sh
python3 scripts/prepare_rental_bundle.py create \
  --prepared-vectors build/prepared-vectors \
  --rotation-fixture build/rotation-benchmark-input.bin \
  --output-dir build/rental-handoff --target rtx-4080-super
```

The package includes a Git bundle, checked inputs and a portable verifier.
It contains source/data; build Linux binaries for the receiving image.
Optional `--verification-dir` records retain their original revision and
scope. They do not make binaries reusable under another commit or path.
Use a new handoff for later source changes; an earlier archive stays frozen.

Copy the archive and both sidecars to the receiving machine. Verify the
external checksum before extraction, then restore into a **new** checkout:

```sh
sha256sum -c rental-handoff.tar.gz.sha256
tar -xzf rental-handoff.tar.gz
python3 rental-handoff/handoff.py verify rental-handoff
python3 rental-handoff/handoff.py restore rental-handoff /path/to/ntt-gpu
```

The portable helper needs Python and Git. It verifies the complete inventory
and hashes before checkout. Restore refuses an existing destination, and
planning requires a clean checkout at the frozen source revision.

Check the shell's Python and CMake before the paid run. The December 5
AutoDL image needed its Miniconda Python on `PATH`. Its CMake 3.22 could
detect CUDA 12.8 but could not configure CUDA C++20. A cached CMake 3.31.6
wheel installed in an isolated Python environment built both schedules.

### TODO: verify AutoDL profiling access at the next rental

- [x] Checked the November 24 AutoDL RTX 4080 SUPER instance.
- [x] Checked the December 5 AutoDL RTX 4080 SUPER instance.
- [x] Checked the [December 9 AutoDL RTX 4080 SUPER instance](journal/2026-12-09.md).

Repeat these probes **before the long batch on each new instance**:

1. Save the instance identity, GPU, driver, CUDA, `nsys --version` and
   `ncu --version`.
2. Trace a small verified CUDA workload with CUDA/NVTX and CPU sampling off.
   Confirm actual kernel activity and its NVTX range in the report.
3. Attempt a small Nsight Compute capture with numeric SM, L2 and DRAM
   metrics. An installed tool or empty report does not establish access.
4. Save commands, logs, reports and permission errors. Record tracing and
   counters separately as confirmed, blocked or unverified.

The December 5 and December 9 probes captured CUDA/NVTX activity and
returned `ERR_NVGPUCTRPERM` for SM, L2 and DRAM counters.
Container root alone does not grant host counters; see
[NVIDIA's permission guidance](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters).
Blocked counters do not prevent independent correctness, timing or working
timeline capture. The batch's later profiles do not replace this early probe.

### Confirm the offer before booking

Ask the provider whether the specific RTX 4080 SUPER Linux offer permits
Nsight Compute to collect numeric SM, L2, and DRAM counters from the
paying customer's session. Ask what host, instance type, and image the
confirmation applies to. An instance with verified access is the target
for D14. [NVIDIA counter permission guidance](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-nsightcompute)

AutoDL documents Docker-based instances and a separate bare-metal option
through support. Vast documents GPU VMs with guest-level system control.
These are routes to ask about. Confirm the exact offer and repeat
`--access-only` on the booked instance to verify numeric access.
[AutoDL instance documentation](https://backup.autodl.com/docs/env/) · [Vast GPU VM documentation](https://github.com/vast-ai/docs/blob/main/linux-virtual-machines.mdx)

### Run the table checks and D14 profiling

On the selected RTX 4080 SUPER, use a clean checkout and the prepared
N=65,536, three-tower, 60-bit vector and its hash manifest. With CMake,
CUDA, Nsight Systems, Nsight Compute and pinned OpenFHE available, run one
command from the restored source checkout.

```sh
python3 scripts/gpu_rental_batch.py --mode gpu --focused \
  --cuda-root /usr/local/cuda --openfhe-prefix /path/to/openfhe-install \
  --prepared-vectors /path/to/prepared --jobs 8 --budget-minutes 20 \
  --build-dir build/focused-gpu --output-dir bench-results-focused
```

The command validates a small CUDA workload, checks that its GPU kernel
appears inside the NVTX range, and checks for numeric SM, L2 and DRAM
counters. It then runs four table checks for each schedule. The
`--table-reuse` case expects one upload and no frees until the last
session ends. The `--table-root-isolation` case expects two uploads,
four frees after the first session ends and eight frees in total. The
`--table-idle-cache` case runs five exact forward transforms across
sequential sessions with a two-plan cache. It expects three uploads,
four frees from eviction, and twelve total frees after dropping the cache.
The `--table-budget-reduction` case keeps one session active, rejects an
unreachable zero-byte limit, then shrinks from three plans to one. It
requires eight frees during the reduction, an exact result from the live
session, and twelve total frees after dropping the cache.
When counter access succeeds, the batch also captures a CUDA/NVTX timeline for the
prepared workload and collects counters for the group-twiddle forward
strided pass. The profiler must record six non-overlapping measured windows,
two per operation, with two strided forward launches in each. The trace and
counter logs must contain complete samples and summaries with matching
primes, roots, seed and schedule. Baseline review requires a recorded source
commit and matching parameters from the validated resident chain. Check the
reported revision against the intended build before accepting D14. For a standalone access check, replace `--focused` with
`--access-only` and omit the prepared-vector and OpenFHE arguments.

After transferring and verifying the archive, reconstruct the evidence
locally. Use the source revision saved before the rental.

```sh
python3 scripts/gpu_profile_probe.py /path/to/extracted/records \
  --expected-commit "$(cat "$FOCUSED_HANDOFF/SOURCE_COMMIT")" \
  --baseline /path/to/baseline/records
```

A missing or mismatched recorded revision fails this command. The direct
probe and the counter run must both print `PROFILE_PROBE_EXACT`. Each
counter export must contain one matching launch.

For one forward strided launch, 65,536 coefficients × 3 towers × 8 bytes
give **1,572,864 coefficient input bytes**. The report divides measured
global load sectors by this payload and separately by measured load
requests. The sector count includes twiddle and modulus loads. The payload
excludes those reads and all stores, so this ratio measures traffic per
useful input byte. Use the raw counters for L2 sectors and DRAM bytes.

The report matches the card model, compute capability and exact vector hash,
and identifies changes in source revision, instance or driver. It keeps
GPU-event and public-call timings separate. The report indicates whether
the workload trace and strided counters are ready for review. The
`reuse`, `root_isolation`, `idle_cache` and `budget_reduction` fields report
each schedule independently. Older archives report `UNVERIFIED` for
missing table checks.
`BLOCKED` indicates a profiler permission error. `UNVERIFIED` covers
missing, incomplete or invalid evidence. A focused run leaves the
existing correctness and timing matrix available through the full queue.
Close D14 after reviewing the numeric report for the accepted source and
workload. Use it with the baseline timings to support the D15 bottleneck
decision. [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)

### Preview and execute the prepared queue

After restoring, review the complete plan without running GPU work:

```sh
python3 rental-handoff/handoff.py plan rental-handoff /path/to/ntt-gpu \
  --cuda-root /usr/local/cuda \
  --openfhe-prefix /path/to/ntt-gpu/build/openfhe-compat/install
```

The plan validates all inputs and prints `gpu_command_for_later`. It includes
rotation timing, extended repeats and deferred local analysis. Set fresh,
disjoint `--build-dir` and `--output-dir` paths as needed.

The focused and full commands each run the access probe before collecting
longer workloads. Use access-only for a separate permission check. If counters
are blocked, preserve the errors and continue independent tests. Keep D14 open.

Run the full batch from a clean checkout when a new baseline is needed.

```sh
python3 scripts/gpu_rental_batch.py --mode gpu \
  --target rtx-4080-super --device-index 0 \
  --cuda-root /usr/local/cuda \
  --openfhe-prefix build/openfhe-compat/install \
  --prepared-vectors /path/to/rental-handoff/prepared \
  --conversion-references /path/to/rental-handoff/prepared \
  --rotation-fixture /path/to/rental-handoff/rotation-benchmark.bin \
  --keyswitch-fixture /path/to/rental-handoff/keyswitch-benchmark.bin \
  --extended-probes --defer-analysis \
  --build-dir build/rental-next --output-dir bench-results-rental-next \
  --budget-minutes 120
```

The runner checks the exact GPU model and capability, then selects it by UUID.
Use the physical index from `nvidia-smi`. A required failure stops dependent
work and retains the evidence. The budget covers builds, checks, measurements
and profiles; it is a cutoff rather than a runtime estimate. Packaging continues
after cutoff. **The script does not stop provider billing.**

## One rental, ordered GPU work

| Order | Work | Retained evidence |
|---|---|---|
| 1 | Verify the card and profiling access | Device/tool identity, trace, counter results or permission errors |
| 2 | Check both schedules before timing | Native OpenFHE comparisons, resident/Hybrid checks and selected sanitizer scopes |
| 3 | Run the matched eight-workload matrix | 64 measurement jobs and 56 sanitizer commands across both schedules |
| 4 | Run controlled NTT comparisons | Resident NTT repeat; 30/60-bit, 40-tower public-call repeats |
| 5 | Optional same-host comparison | 48 additional measurement jobs if a CPU baseline from this exact host is required |
| 6 | Time CKKS rotations and full Hybrid key switching | Rotation pairs and, when the key-switch fixture is included, full-call wall times with exact ciphertext checks |
| 7 | Capture operation profiles | Separate NTT/conversion captures and the 40-tower conversion timeline/SQLite export |
| 8 | Export and verify | Raw records, hashes, analysis inputs and archive |

`resident_cuda_hybrid_exact` checks digits, both key-switch contributions,
ModDown, ciphertext residues and decoded slots. It covers key switching,
relinearization, left/right rotation and a hoisted `[1, 0, -1]` batch at full
and reduced levels. The Barrett primitive has its own exactness and sanitizer
checks; it is not selected in timed NTT dispatch.

The separate `resident_cuda_hybrid_parameter_matrix` gate adds 21 cases with
different prime settings, digit group sizes and active levels. Retain its
exactness log for each schedule before collecting timings.

Extended probes run `ntt_resident_cuda_tests --table-reuse` for both schedules.
The probe requires one completed table upload with four CUDA allocations and
four copies. It checks an OpenFHE forward result after the uploader closes,
requires zero frees at that point, and requires four successful frees after
the last session and completion handle release. A private-table fallback
fails the reuse probe. The batch retains the status and
`device-table-reuse-<schedule>.log` and continues independent profiling.
The extended and focused queues also run the changed-root, idle-cache and
budget-reduction tests on each schedule. Inspect each result independently.

Each schedule has 32 matrix measurement jobs. Complete the same inputs,
primes, roots, seed and timing scopes before comparing versions. The default
matrix runs schedules sequentially; controlled repeats use
legacy/group/group/legacy order to expose drift.

### Compare CPU and GPU on the same rental host

The same-host comparison is optional. The default plan puts standalone
OpenFHE timing on the local CPU. If the comparison requires the rental's CPU,
add `--same-host-cpu` when planning a restored handoff or running the GPU
batch. Older archives retain their frozen source and commands.

The [comparison collector](../scripts/same_host_comparison.py) reuses the
group-twiddle build after its native exactness and sanitizer gates pass.
It also runs the CPU benchmark protocol check. The CPU baseline is pinned
OpenFHE 1.6.1's sequential per-tower NativeVector implementation, compiled
on the same host. This is not a tuned parallel CPU or full CKKS comparison.
Its [CPU code](../src/openfhe_bench.cpp) and the
[shared operand generator](../include/ntt/benchmark_inputs.hpp) define exactly
what is measured.

The eight cells use N=4,096/65,536, 3/40 prime towers and 30/60-bit primes.
Every scope receives the same primes, roots and seeded operand arrays.
Each operation uses five warmups and 50 samples per pass:

1. Pass 1 runs CPU, GPU public calls, then GPU device events.
2. Pass 2 reverses that order: GPU events, GPU public calls, then CPU.

Keep the two passes separate to see drift. A full-call comparison divides
the CPU median by the GPU public-call median; above one favors GPU, below
one favors CPU. Forward NTT, inverse NTT, pointwise product and complete
polynomial multiplication each get their own row. The complete GPU operation
uses the fused public multiply call. Both implementations check exact results
outside measurement, and setup/input resets are excluded. GPU public calls
include transfers and host-facing work; device-event intervals exclude them.
The CPU/device-event ratio is retained separately and is not full-call speedup.
Event and public-call measurements are separate experiments, so subtracting
their medians does not isolate transfer cost.

Records include CPU/GPU identity, visible CPU affinity and cgroup limits,
OpenFHE build settings, executable fingerprints, sample quantiles and all
raw samples. Record virtual/shared host limits when interpreting CPU results;
the reported CPU count alone does not establish available compute capacity.
The two passes and p5/p95 sample quantiles are not a confidence interval.
No single aggregate speedup combines unlike workloads or machines.

After archive export, local analysis revalidates the native gates, hashes,
matrix, input identity and summaries before producing
`gpu-cpu-comparison.json`, `.csv` and `.md` in its output directory. Each
contains 64 operation rows: eight cells, two passes and four operations.
The Markdown table is ready for review before publication. Failed, missing,
simulated or mismatched comparison data cannot produce an accepted export.
These files supplement the historical November 14 chart; they do not
overwrite it or retroactively supply a December 1 CPU denominator.

### Capture the resident timeline and export evidence

The batch uses separate NVTX binaries for profiling. It labels setup,
warmups, samples, verification and cleanup, and attempts Nsight Systems and
Nsight Compute independently. With `--extended-probes`, it captures the
60-bit, 40-tower conversion case and exports SQLite for local inspection.

Attribute costs inside measured `ntt.sample` ranges. Whole-process totals can
include setup or verification outside the timers. Keep instrumented timings
separate from benchmark samples. Missing tools, blocked counters and empty
captures remain explicit limitations. See
[offline profiling preparation](offline-gpu-preparation.md#prepare-profiles-without-renting)
and [collector options](offline-test-tooling.md#optional-selected-profiling)
for individual experiments.

### Read and export the batch record

| File | Meaning |
|---|---|
| `batch.json` | Overall status, source/device identity and stage outcomes |
| `paired/` | Both schedules' exactness, sanitizer logs and raw matrix records |
| `controlled-repeat.json` | Ordered resident repeats and binary/log fingerprints |
| `same-host-comparison.json` | Optional ordered CPU/GPU records; raw logs use the `same-host-` prefix |
| `ckks-rotation-pairs.log` | Paired rotation records; summaries are in `batch.json` |
| `clocks.csv` | Device telemetry when available |
| `SHA256SUMS` | Saved-file fingerprints |

The runner creates a sibling `.tar.gz`, checks every archived file, and writes
`.tar.gz.sha256` and `.tar.gz.verify.json`. A verified archive can contain a
failed run: read `batch.json` and both child reports before accepting results.
With `--defer-analysis`, copy and verify the evidence locally before releasing
the rental, then analyze the directory containing `paired/`:

```sh
shasum -a 256 -c bench-results-rental-next.tar.gz.sha256
tar -xzf bench-results-rental-next.tar.gz
python3 scripts/analyze_gpu_batch.py bench-results-rental-next \
  --output-dir build/rental-analysis
```

Completed extended repeats appear in `public-repeats.csv`; partial failures
stay in the raw archive and are excluded from comparisons. Preserve raw
records and each machine's identity rather than pooling unlike devices.

## When to rent, and when to stop

Rent after source, inputs and offline builds are ready. Confirm tool and
counter permissions before committing the long session. Run correctness
before timing, retain failures, and stop dependent work when a required gate
fails. Export and verify the archive before ending billing.

Choose the next optimization from the recorded operation costs. The
[roadmap](openfhe-integration-plan.md) tracks D14/P2 and the evidence needed
to advance it.

## Evidence to close D11 through D15

| Gate | Evidence to keep |
|---|---|
| D11 / B01 | Card model, UUID, compute capability, driver and CUDA versions, host compiler, OpenFHE build identity, source revision and clocks |
| D12 / B02 | Native sm_89 build and smoke, allocation/upload fault injection, cleanup and invalid-input checks. Record actual driver/context failures separately from pre-call injection. |
| D13 / B03 | Exact CUDA, pinned OpenFHE and CPU reference comparisons at N=4,096, 8,192, 16,384, 32,768 and 65,536. Keep the 30/50/55/60-bit and up-to-40-tower matrix logs, including Compute Sanitizer outcomes for its selected scopes. |
| D14 / B04 | Separate GPU-event and public-call samples, CUDA/NVTX timeline, and numeric counter evidence for the forward strided pass. Keep sectors per request, requested-byte accounting with the denominator identified, L2/DRAM traffic, occupancy and register data. |
| D15 / B04 | Verify the archive locally, publish the baseline and identify the first bottleneck supported by the measurements. |

The batch requests Nsight Compute memory tables, occupancy and launch
statistics specifically for the forward strided kernel. Inspect the report
for that kernel and numeric measurements before accepting it. If counters
remain blocked, keep the exactness, sanitizer, timing and trace evidence
and leave D14/B04 open. [NVIDIA Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
