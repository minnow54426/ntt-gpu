<div id="device-buffers-and-the-backend-boundary" aria-hidden="true"></div>

# What a GPU polynomial handle must know

A pointer and a length cannot tell us which primes an array uses, whether it
contains coefficients or evaluations, or whether its producer has finished.
A GPU calculation may still be running after the CPU submits it. This design
therefore keeps the array’s description with its owner and progress record.
A **layout** describes what the numbers mean and their order. A **completion**
lets later code find out whether the queued work finished successfully.

This page records design milestone D9 for N=65536. D7, D8 and D9 are work
items in the roadmap, not calendar dates. A backend is the part of the
program that performs operations on a selected device. [D7](openfhe-representation-contract.md)
defines the arrays, [D8](openfhe-hybrid-operation-graph.md) defines Hybrid
operations, and [the ADR](architecture-decision.md) accepts the design.
The separate [resident prototype](resident-operation-chain.md) implements a
bounded subset; the full backend, device cache and production OpenFHE dispatch
remain proposed.

## 1. What D9 delivers

| Artifact | State after D9 |
|---|---|
| Immutable parameter snapshot, layouts, views, cache identities and dependency checks | Implemented as a portable host metadata prototype |
| Backend, immutable polynomial, stream and completion interfaces | Compile-checked abstract proposal; no runtime factory |
| OpenFHE metadata bridge | Checked against actual D8 Hybrid outputs and evaluation-key parameters |
| CUDA allocations, streams, events, asynchronous copies and cache eviction | Proposed lifecycle; not implemented by these headers |
| OpenFHE adapter and device dispatch | Proposed first seam; implementation follows acceptance and native GPU gates |

The portable rules live in [backend_contract.hpp](../include/ntt/backend_contract.hpp),
the abstract interfaces in [backend_api.hpp](../include/ntt/backend_api.hpp),
and their tests in [backend_contract_tests.cpp](../tests/backend_contract_tests.cpp).
`ntt::proposal` marks these as design interfaces, with no complete runtime factory.
They add no CUDA or OpenFHE dependency to the standalone build.

The [existing wrapper](cuda-buffer-dataflow.md) has separate ownership/input
fixes. The [resident prototype](resident-operation-chain.md), added November 16,
passed native checks on December 5. New cache cases still await GPU verification.
Neither promotes this full proposal to a production backend.

## 2. Carry the complete polynomial identity

The `Parameters` object makes its own copy of the following values. They
cannot change after construction, even if the caller changes the originals:

- ring dimension N;
- full, ordered Q and P lists, each containing the exact modulus and primitive
  2N-th root;
- full-context digit width α, which must not be recomputed after dropping Q towers.

Its factory rejects invalid dimensions, composite or duplicate moduli, invalid
roots, and invalid digit geometry. For these power-of-two rings, the root test
is ψᴺ = −1 mod q; together with prime q and q ≡ 1 mod 2N, it establishes order
2N. The semantic bound is q < 2⁶³. The initial device shape is narrower:
N=65536 and canonical 50–60-bit primes. A valid shape still needs an available
backend and an operation verified on the selected GPU.

Alternative primitive roots can be mathematically valid metadata. The first
OpenFHE adapter must import the exact existing roots and respect D7's shared
FTT-cache constraint; support for conflicting custom-root contexts is not implied.

Q is the ciphertext’s prime list and P is an auxiliary prime list used in
key switching. M counts all Q primes; L counts those still active; K counts
P primes. A basis is an ordered selection from those lists. `PolynomialLayout`
records that selection with `TowerRef {Q or P, index}`. It also records
whether the array contains coefficients or evaluations (its domain), how
they are ordered, and how residues are encoded. Dropping a level reduces L
but retains the full original parameter description. Upstream [`ILDCRTParams`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/ildcrtparams.h#L135-L149) constructs towers in the supplied modulus/root order; [`GetAllElements()`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly.h#L879-L889) exposes their individual polynomials.

| Field | Initial supported contract |
|---|---|
| Coefficient domain | Natural coefficient order |
| Evaluation domain | OpenFHE-compatible bit-reversed slot order |
| Residues | Canonical `uint64_t`, 0 ≤ x < q for each tower |
| Packing | Tower-major; each selected tower has exactly N consecutive residues |
| Device identity | Device ordinal plus backend-session identity |
| Allocation identity | Registry ID plus generation; never an OpenFHE object address |

Montgomery and lazy residues are explicit enum values but rejected by this
prototype. They cannot enter the canonical kernels under a different label.
The host-value validator checks the exact element count and every residue.
An adapter must verify the outer DCRT format and each tower's format, dimension,
modulus and root before constructing this layout; relabeling data is not conversion.

Forward requires coefficient input and returns evaluation layout. Inverse
requires evaluation input and returns coefficient layout, including the existing
N-inverse normalization. Pointwise multiplication requires identical evaluation
layouts. Parameter equality compares complete values, not hash equality alone.

## 3. Make views explicit and bounded

The planned runtime keeps its own registry of allocated buffers. A public
view identifies a buffer by ID and generation number, then selects its first
tower, tower count and active Q count. The generation prevents an old handle
from referring to a reused ID. Validation checks that the buffer is still
alive, belongs to the right device/session, and is large enough for the
selected whole towers. Size calculations reject integer overflow.

\[
\operatorname{offset}(t,i)=8(tN+i),\qquad
\operatorname{bytes}(T)=8NT.
\]

At N=65536, one tower is 524,288 bytes, or **0.5 MiB**. A whole-tower subview refers to part of the same buffer without copying it.
It cannot modify the input, and it keeps both the buffer and the record of
when its data become ready alive.
Arbitrary coefficient strides and partial-tower views are deferred.

A reduced QP basis is a particularly important boundary:

| Basis | Logical order | Indices in the full five-Q/three-P key |
|---|---|---|
| Full QP, L=5 | q₀ q₁ q₂ q₃ q₄ p₀ p₁ p₂ | 0 1 2 3 4 5 6 7 |
| Active QP, L=4 | q₀ q₁ q₂ q₃ p₀ p₁ p₂ | 0 1 2 3 5 6 7 |

Shortening the full allocation to seven towers produces q₀…q₄,p₀,p₁, which is
wrong. The validator rejects that attempted L=4 view. The upstream [`EvalFastKeySwitchCoreExt`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L398-L418) uses the full-key offset for exactly this case. Materialize active QP in
a fresh contiguous allocation using the explicit tower map. A Q prefix alone
can use a zero-copy prefix view; the full key's P suffix can also be viewed
without copying. For initial Hybrid execution, gathering the active key into
a packed immutable snapshot is the simple proposed option; strided key access
requires a separately accepted kernel contract.

The proposal returns fresh output allocations for forward, inverse and
pointwise operations. Inputs are immutable, and output aliasing is rejected.
Existing kernels may still mutate a private output or private scratch buffer.
An initial implementation may therefore need an extra device-to-device copy;
that cost must appear in benchmarks. Public in-place operations wait for a
separate alias and concurrency design.

## 4. Submit work with an explicit completion

`Backend` proposes `create_stream`, `upload`, `forward`, `inverse`, `pointwise`,
`subview`, `download`, and `close`. `Submit` carries an owned stream lease and
owned dependency handles. `PendingPolynomial` couples an immutable result
handle with its completion. This is the intended usage, not a runnable backend:

```cpp
Submit queue{backend.create_stream(), {}};
auto resident = backend.upload(coefficient_layout, host_values, queue);
auto transformed = backend.forward(resident.value, queue);
auto copy = backend.download(transformed.value, queue);
auto evaluation_values = copy->wait_values();
```

The upload must validate and copy the borrowed host span into owned staging
before returning. Download owns its host destination and exposes values only
after successful completion. The same stream orders this example; a consumer
on another stream must explicitly depend on the producer's completion.

| Producer state | Consumer rule |
|---|---|
| Pending, same stream | FIFO stream order establishes the dependency |
| Pending, different stream | Queue a wait for the exact producer event and generation |
| Succeeded | Consumption is allowed after actual event success is established |
| Failed | Reject the consumer and propagate the producer error |
| Different device or backend session | Reject; peer transfer is not part of this API |

Every submitted operation receives a monotonically increasing ID in its backend
session. Only earlier submitted completions can be dependencies; callers cannot
manufacture future events or introduce cyclic waits. Each completion owns one
immutable event instance. Re-recording an event behind an existing completion
handle is forbidden.

The host prototype checks metadata supplied as trusted registry records. The
runtime must resolve every handle through its private registry, refresh event
status, and issue actual `cudaStreamWaitEvent` calls. Passing the prototype a
fabricated record does not create a CUDA event or prove synchronization.

## 5. Keep resources alive through completion

A lease is a reference that keeps a resource alive. A pin is a lease held
by unfinished work. Each submitted operation pins its input and output
buffers, work queue, precomputed tables, keys, temporary CPU transfer buffers
and GPU scratch space. The backend retains these
pins even when the caller drops the returned completion. Discarding a handle does not cancel queued GPU work. Temporary memory can
be reused only after every operation that might access it has finished, or
after the runtime proves that the device has stopped accessing it. This
proved stopped state is called quiescence.

The proposed lifecycle is:

1. Validate all metadata, capability and dependency handles before submission.
2. Reserve output/scratch and cache leases under the appropriate locks.
3. Submit work and record a completion event; retain all pins in an operation record.
4. On success, publish readiness and release operation pins.
5. On failure, mark the result failed and quarantine affected resources until
   the stream/device is drained or torn down safely.

**A failed event is not evidence that the device has stopped using memory.**
The `can_retire` prototype permits retirement only with zero external leases,
zero in-flight pins, and either successful readiness or proven quiescence.
Runtime pin counts are registry facts, not guesses from `shared_ptr::use_count`.
A budget exhausted by pinned entries produces backpressure or a reported
allocation failure; it never permits eviction of a live entry.

The backend state should use `unique_ptr<Impl>`, move-only allocation owners,
and a device guard on every runtime call. Constructors must unwind partial
allocation safely. `close()` stops submission, drains work, reports errors and
invalidates further use; destructors are nonthrowing. Outstanding leases retain
backend state until safe release. An unrecoverable context failure needs a
quarantine/teardown policy rather than immediate pool reuse.

D5 identified a raw-`Impl*` constructor-failure leak in the existing wrapper.
This proposal specifies the replacement discipline. Subsequent
[offline preparation](offline-gpu-preparation.md) fixes baseline ownership with
`unique_ptr` and device guards; native allocation-failure injection and teardown
tests remain in the accepted implementation backlog.

## 6. Cache semantic identities, then pin leases

A cache saves tables or keys so later operations can reuse them. Each cache
belongs to one session and device. A hash can quickly find a likely match,
but reuse still requires comparing every field that affects the result.
A pointer, N alone, or an OpenFHE key tag does not identify all those fields.

| Cache | Required identity |
|---|---|
| NTT plans/tables | Device/session, N, exact ordered q/ψ pairs, encoding, table convention, arithmetic revision |
| Digit conversion plans | Full parameter context including α, L, digit index, ordered source/complement bases, conversion-rule revision |
| Evaluation-key material | Device/session, full context, immutable material ID/generation, key tag, key kind and index, packing revision |

The upstream [`GetTables`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/math/hal/intnat/transformnat-impl.h#L718-L730) is the concrete cache behavior reviewed here.
The NTT plan bundles forward/inverse powers and normalization constants. Its
current table convention is natural ψ powers including the N endpoint. It
cannot reuse an OpenFHE bit-reversed FTT table as if the two layouts were equal.
A forward/inverse plan may share identity because both directions are included;
the operand's domain still controls which operation is valid.

For digit d, the conversion-plan validator derives its contiguous Q partition
using the full α, then verifies the exact ordered active-Q/P complement. Its
rule revision includes D8's uncentered, **unreduced approximate CRT sum**, implemented by upstream [`ApproxSwitchCRTBasis`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L938-L982). A
canonical-CRT plan is a different operation. ModDown needs a distinct plan kind
for its P→active-Q conversion and P-inverse scale (see [`ApproxModDown`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L1020-L1055)); the prototype's
`ConversionPlanKey` covers digit extension only.

The proposed cache copies the evaluation key’s A/B arrays into snapshots
that cannot be changed. These evaluation-key arrays support encrypted
operations; the secret key itself is not uploaded.
The actual OpenFHE input arrays come from [`GetAVector()`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/include/key/evalkeyrelin.h#L129-L151) and [`GetBVector()`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/include/key/evalkeyrelin.h#L159-L181); [`GetKeyTag()`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/include/cryptoobject.h#L130-L132) returns a tag, not a digest of those arrays.
A material ID/generation is assigned to that snapshot. Mutating the original
OpenFHE key requires a new snapshot and identity. A rotation index or
relinearization component is part of the identity; equal tags do not establish
equal key data. Packing validates digit count, full QP order and every residue.

If a requested item is missing, the planned cache creates one pending entry
under a lock. Other requests share that entry instead of uploading it again.
Consumers on another stream wait for its upload event. Each reader keeps
the entry alive until its own work finishes. A least-recently-used (LRU)
policy may remove old entries only when no caller or GPU work still uses them.
These are device-cache requirements. The separate host-table coordinator below
implements CPU construction and admission; device upload and retirement remain
unimplemented.

The abstract API exposes `cache_stats()`, `set_cache_budget(bytes)`, and
`trim_cache()`. Statistics count allocated cache bytes including pending uploads,
with pinned bytes counted once per entry; operand/scratch pools are separate.
Budget is reserved before allocation. Lowering the budget evicts eligible entries
first and fails if live pins prevent the requested bound. Trimming returns only
bytes actually freed. [ADR 0001](architecture-decision.md#5-choose-initial-cache-and-admission-limits)
selects the initial budget and admission policy; their runtime implementation is pending.

Hoisting means computing a polynomial’s digit decomposition once and reusing
it for several operations, such as rotations. The resulting digit arrays
are explicit read-only results rather than hidden global cache entries.
Their provenance includes the complete parameter snapshot, source allocation
ID/generation, complete active-Q view, domain/order and rule revision. The
prototype rejects stale or incompatible provenance. Reuse across rotation keys
is permitted only when that input/context is unchanged and each key matches
the same Q/P/α context; the digits do not depend on a particular key's A/B data.
A private registry must also validate that the referenced source exists and
has the claimed layout.

### Offline host-table cache

[`HostPlanCache`](../include/ntt/host_plan_cache.hpp) is an experimental,
thread-safe coordinator for immutable **CPU tables**. It accepts the NTT and
digit-extension keys above and compares their complete semantic identities.
Equivalent parameter snapshots share an entry even when their addresses differ.
ModDown, evaluation-key material and hoisted ciphertext data are outside this API.

`acquire(key, reserved_bytes)` reserves payload credits and returns a read-only
lease. Only the first caller receives a construction ticket. Later callers
share the pending entry. The ticket copies a private snapshot at `commit`,
so changing the caller's original vector cannot change cached values. Readers
can check readiness or wait with an explicit timeout; admission itself never
waits for the caller to release another lease.
Repeated lookups use the same reservation for a given key.
`wait_for` reports that construction finished, including failure; `values()`
then returns the table or rethrows the construction error.

Keep a lease while using its borrowed values, including queued CPU work.
Only ready, unleased entries can be evicted in least-recently-used order.
Failed or abandoned construction wakes readers and returns its reservation;
a retry cannot change an older failed lease. Closing admission rejects pending
construction while retaining ready tables and credits until their readers finish.

The default payload budget is 256 MiB with at most 1,024 cached entries.
Pending reservations count against the budget. Published tables charge their
actual vector capacity, and pinned bytes count each entry once. A failed budget
reduction changes neither the budget nor eligible entries. `trim()` reports the
capacity bytes actually deallocated, not estimated table size or operating-system
RSS. Metadata and caller-owned construction scratch are outside this payload budget.

Both CUDA entry points use the same
[host NTT table packer](../include/ntt/cuda_plan_tables.hpp). For each tower,
the forward and inverse tables occupy consecutive `N + 1` entries in
their respective buffers. The moduli and inverse lengths follow the same
tower order.

The [resident CUDA setup](../include/ntt/resident_ntt_tables.hpp) leases this
immutable host payload from a process-wide cache. Its key contains the ring
dimension, ordered moduli and roots, and table convention. It can share
CPU tables across devices. Within one CUDA context, overlapping sessions
can share device tables. The registry charges shared tables once against
its device budget and reserves staging for uploads. Private device tables
use the session budget. When the host cache is full or a pending builder
exceeds the 30-second wait, setup packs a private host payload.

The setup owner retains its lease until the stream synchronizes. A failed
upload releases it only after a successful drain. An undrained setup pins both
its device buffers and the source table. The
[host tests](../tests/host_plan_cache_tests.cpp) exercise concurrent lookup,
cache pressure, exact packing and simulated upload failure. The
[December 9 test](journal/2026-12-09.md) verified overlapping device leases.
Scoped idle eviction, budget reduction and changed-root isolation still need
native verification.

### Device NTT ownership prototype

The [CPU registry](../include/ntt/device_ntt_registry.hpp) models one CUDA
device and context generation. Sessions request the exact ordered table key.
One caller owns the pending upload. Other callers receive leases on that
generation and may submit work only after confirmed upload completion.
Every queued reader holds a separate pin until completion is proven.

Device and staging reservations have separate limits. A failed upload retains
both until drain is confirmed. Drain returns the staging reservation.
A table can begin retirement once uploads and readers are quiescent and
all session leases are released. Device credits return only after the adapter
confirms a successful free. The registry counts payload bytes and tracks
those decisions.

Resident CUDA setup places its four allocations in one
[`ResidentNttDeviceTables` owner](../include/ntt/resident_ntt_tables.hpp).
The owner publishes addresses after setup stream synchronization and
reports retirement success only when every CUDA free succeeds.

The adapter shares this owner across overlapping sessions with the exact
same table key and CUDA context ID. It queries the driver through CUDA's
runtime entry-point API. Toolkits without that entry point use private
device tables. A pending reader waits for setup completion before submitting
its own stream work. The operation journal retains each context's lease
through queued work, and setup retains its owner when a drain fails.
The default resident entry point retires the plan when the last lease ends.
A failed free leaves the plan charged in the registry.
[NVIDIA CUDA context management](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__CTX.html)

The experimental cache scope keeps completed tables available to later
sessions in the same CUDA context. The registry moves an entry to the
most-recently-used end when its last lease and reader finish. On a cache
miss, it first checks staging capacity and whether enough idle device
tables can be freed. It marks the selected idle plans before unlocking
for the CUDA frees. Concurrent callers can continue using other entries.
Only confirmed frees return credits. The scope must finish in its owning
context after its last session drains. Native validation is queued before
the cache becomes a production option.

Lowering the device budget uses the same idle eviction order. The old
limit stays visible while frees run. Cache hits on unselected plans can
proceed, and new allocations and concurrent budget changes receive a
busy error. A request below the bytes held by live work fails before
eviction. If a free fails and the remaining charge exceeds the requested
limit, the old limit stays in effect. Confirmed frees still return their
credits, and failed frees stay charged.

## 7. Budget the Hybrid lifetimes

D8 defines the operation order; D9 specifies how long each buffer must
survive. Keep a digit’s coefficient scratch until conversion to its other
primes finishes. Keep each evaluation digit until every multiply-accumulate
(MAC) with key arrays B/A has finished. The running QP sums must survive
until ModDown or a later QP operation completes. Keep P scratch and Q
corrections through the final transforms and subtraction. Every reader
retains the keys and tables it needs.

For the full D8 fixture M=L=5, K=3, α=3, β=2 at N=65536:

| Storage | Logical size | Lifetime |
|---|---:|---|
| Input Q polynomial | 2.5 MiB | Upload through last decomposition reader |
| Two assembled QP digits | 8 MiB | Hoist result through last MAC reader |
| Two QP accumulators | 8 MiB | MAC through last ModDown/delayed reader |
| Two final Q outputs | 5 MiB | Returned immutable outputs |
| Full two-digit A/B key | 16 MiB | Cached snapshot plus in-flight reader pins |

The sizes follow 8NT bytes per T-tower polynomial. They are logical payloads,
not a measured or proven peak allocation bound. Streaming digits can release
scratch earlier; preserving a hoist for several rotations keeps all digits
alive. Allocator alignment, twiddle tables, host staging, concurrent streams,
conversion scratch and out-of-place copies add memory. D10 accepts explicit
budgets and fail-fast admission in ADR 0001; P2/P3 must measure actual live bytes.

## 8. Integrate OpenFHE through a transactional adapter

The proposed first seam is an **explicit opt-in DCRT format-conversion adapter**
with [`SetFormat`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/ilelement.h#L474-L478)-equivalent behavior. It does not replace OpenFHE's global
[`DCRTPoly::SwitchFormat`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L1956-L1969) or patch every NativePoly call. This small boundary tests exact
tower packing, transform ordering, ownership and failure handling before Hybrid
GPU integration adds conversion and key-material lifetimes.

The host operation is synchronous even if its internal backend is asynchronous:

1. Snapshot the DCRT context and validate all tower metadata, labels and values.
   If the requested format already matches, return without conversion.
2. During preflight, select the device route or an explicitly permitted CPU route.
3. Pack each tower using [`ConvertToInt()`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/math/hal/intnat/ubintnat.h#L1420-L1424) into canonical tower-major storage.
   Do not reinterpret OpenFHE native integer objects as a flat `uint64_t*`.
4. Upload, transform, download and wait. Import into a private candidate object,
   set each tower's actual format and the DCRT format, and verify metadata.
   Compare upstream [`NativePoly::SetValues`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/poly-impl.h#L226-L243) and the label-only [`DCRTPoly::OverrideFormat`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly.h#L875-L877); neither should accidentally transform an already-computed result.
5. Replace the caller's object only after the entire candidate succeeds.

The caller must serialize access to the same host object during the operation.
The candidate preserves strong exception safety: a failed upload, launch,
completion, download or import leaves the original host object unchanged.
This is a proposed guarantee; it requires adapter and fault-injection tests.

| Situation | `RequireDevice` | `AllowCpuBeforeSubmit` |
|---|---|---|
| Invalid metadata, residues or format labels | Error | Error |
| Already in the requested format, valid input | No-op | No-op |
| Available, supported and verified device operation | Device | Device |
| Device unavailable, valid unsupported shape, or unverified operation | Error | CPU before submission |
| Any failure after submission | Propagate error | Propagate error |

CPU fallback uses a private host candidate too. No automatic CPU retry occurs
after device submission. A caller may explicitly retry the unchanged original
after handling the backend error. An unverified CUDA operation cannot advertise
production support merely because a kernel compiles; a diagnostic harness can
run the native exactness gates to establish that capability.

## 9. Verification and D10 acceptance

`backend_contract_check` runs in the normal CPU build. It checks valid and
invalid roots/parameters, immutable snapshots, domain transitions, canonical
host values, byte overflow, reduced-QP mistakes, view ranges, stale generations,
aliasing, stream dependencies, failed-resource retirement, cache identities,
hoist provenance, and preflight-only fallback.

The opt-in `openfhe_hybrid_graph` additionally imports real pinned OpenFHE
parameters at L=5,4,3,1 and checks the proposed active QP layout and key indices
against actual Hybrid outputs and full-context key towers. It retains D8's
18 cases and exact residue-array comparisons.

```sh
.venv/bin/cmake --build build/openfhe-compat/ntt-build -j2
.venv/bin/ctest --test-dir build/openfhe-compat/ntt-build --output-on-failure -j2
```

D10's [accepted ADR](architecture-decision.md) records these decisions:

- the immutable, out-of-place initial API and its device-to-device copy cost;
- the DCRT format adapter as the first seam and its preflight-only fallback;
- private-registry provenance, resource pins and error quarantine;
- cache upload coordination, memory budget and backpressure;
- the ordered implementation backlog: RAII/failure cleanup, native exactness,
  resident NTT backend, adapter tests, then conversion/Hybrid integration.

Required runtime tests include partial-constructor failure, wrong device,
concurrent cache misses, missing event waits, completion abandonment, cache
pressure with live readers, asynchronous failure and drain, and host rollback.
None is replaced by metadata simulation. Real CUDA execution, complete Hybrid
GPU support, CKKS application integration and performance remain later gates.
