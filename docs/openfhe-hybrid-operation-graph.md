<div id="openfhe-hybrid-key-switching-the-exact-operation-graph" aria-hidden="true"></div>

# How OpenFHE Hybrid key switching works

Key switching changes a ciphertext’s key representation without decrypting
its data. Hybrid key switching groups its prime towers into chunks called
digits. For each chunk it computes residues under additional primes,
multiplies by evaluation-key arrays, and adds the products into two outputs.
It then reduces those outputs back to the original active prime set.

This page follows **OpenFHE 1.6.1**, commit
`b59e1f291965f14fbee5172cd83a20f5b856204f`, at N=65536 with NativeInteger 64.
Read the [representation guide](openfhe-representation-contract.md) first:
a tower is one prime-modulus array, and its format determines whether it
contains coefficients or NTT evaluations. A basis is an ordered prime list.
Q is the active ciphertext basis; P contains extra primes used during
switching. QP means the Q towers followed by the P towers; in formulas it
also denotes the product of those primes.

[The CPU tests](../tests/openfhe_hybrid_tests.cpp) compare real OpenFHE PKE
arrays with an independent unreduced-CRT formula. The resident prototype and
opt-in adapter implement the graph. The frozen `cd3b2f2` CUDA path passed
the [December 1 RTX 4080 checks](journal/2026-12-01.md#run-the-frozen-validation-batch-on-an-rtx-4080).
Source excerpts are © 2022 OpenFHE,
under [BSD 2-Clause](site-assets/licenses/OpenFHE-BSD-2-Clause.txt).

## 1. Read the complete path

The ordinary path starts at [`KeySwitchCore(c,key)`][core]. Its output is two
**contributions** in the active Q basis, ordered **B first, A second**.
The [`KeySwitchInPlace`][in-place] wrapper decides how to combine them with existing components.

<details markdown="1">
<summary>Read the core’s actual call chain</summary>

[OpenFHE · `keyswitch-hybrid.cpp:295–298`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L295-L298)

```cpp
std::vector<DCRTPoly> KeySwitchHYBRID::KeySwitchCore(const DCRTPoly& a, const EvalKey<DCRTPoly> evalKey) const {
    return EvalFastKeySwitchCore(EvalKeySwitchPrecomputeCore(a, evalKey->GetCryptoParameters()), evalKey,
                                 a.GetParams());
}
```

Precomputation produces the digit arrays. The fast core multiplies them by
key arrays, adds the products (multiply-accumulate, or MAC), and reduces the
two results to the active Q basis.

</details>


<ol class="site-plan">
<li><strong><a href="https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L300-L366">Split the active Q towers</a></strong><span>Contiguous groups of up to α towers form the digits. Keep their original evaluation arrays.</span></li>
<li><strong><a href="https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L300-L366">Convert each digit to coefficients</a></strong><span>Inverse NTT only the towers in that digit.</span></li>
<li><strong><a href="https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L938-L982">Extend to its complement</a></strong><span>Approximate CRT produces coefficients in every other active Q tower and every P tower.</span></li>
<li><strong><a href="https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L300-L366">Return the complement to evaluations</a></strong><span>Forward NTT those new towers, then stitch them around the saved original digit towers.</span></li>
<li><strong><a href="https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L389-L421">Multiply and accumulate in QlP</a></strong><span>All digits contribute to two evaluation arrays, using the B and A key vectors.</span></li>
<li><strong><a href="https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L1020-L1055">Reduce each accumulated result</a></strong><span>Inverse NTT its P towers, approximate-switch P to active Q, forward NTT the correction, subtract, and multiply by the inverse of P.</span></li>
<li><strong><a href="https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L203-L215">Update the ciphertext</a></strong><span>Add the first contribution to c0; add or replace c1 according to the caller.</span></li>
</ol>

Notice which arrays actually change format. During extension, OpenFHE keeps
the digit’s original evaluation towers. During ModDown, it keeps the Q
evaluation towers. It does not inverse-transform and forward-transform
every Q_lP tower at each step.

The resident prototype runs steps 1–4 through
[`Session::hybrid_digits`](../src/resident.cpp). It takes the complete active
Q array in evaluation form and produces one evaluation array in active QP
order per digit. It reuses the inverse NTT, approximate CRT and forward NTT
operations. For a disjoint complement, it converts the contiguous groups on
either side of the digit separately and copies the original digit back
between them. That keeps the Q/P order and allows each conversion to stay
within the basis plan's tower limit.

For steps 5–6, `Session::upload_hybrid_key` packs the active Q towers and
reads the P towers from their full-context offsets. `Session::hybrid_accumulate`
computes both channels in QP. Each digit adds its products into the same two
buffers. Once all digits contribute, the existing `Session::mod_down`
reduces each channel to active Q. The API returns B and A by name.

The host transport compares every digit, both QP contributions, and both
ModDown outputs with pinned OpenFHE. Key packing uploads each active key
channel once, and the operation chain leaves its intermediates resident.
The `resident_cuda_hybrid_exact` fixture passed on both CUDA schedules in
the December 1 run.

The [opt-in OpenFHE adapter](../include/ntt/openfhe_hybrid_adapter.hpp)
accepts an evaluation-form `DCRTPoly` and its CKKS Hybrid evaluation key.
It validates the active Q prefix and full QP key arrays, including each
tower's root and storage format, before creating a resident session. It
returns the reduced contributions as two evaluation-form OpenFHE
polynomials named `b` and `a`. The caller chooses the session factory.

The adapter waits for both downloads and closes the session before returning
either output. Host tests cover a shortened Q level with diagnostic and
generated keys, malformed inputs before session creation, and a failure
during cleanup after the outputs have been computed.

For two- and three-component ciphertexts, the opt-in
`hybrid_key_switch_in_place` wrapper switches the last component and
applies the returned contributions to private copies. It adds B to
`c0` in both cases. With two components it replaces `c1` with A. With
three components it adds A to `c1` and removes `c2`. The final
`SetElements` move keeps the existing ciphertext object and its metadata.

The opt-in `hybrid_relinearize_in_place` wrapper looks up multiplication
keys using the ciphertext's key tag. Component `c2` uses the first key
in the vector, `c3` uses the second, and so on. Each switch adds B to
`c0` and A to `c1`. The wrapper commits both outputs together after
all the switches succeed. It opens one resident session per switched
component and uses OpenFHE to convert coefficient-form inputs.

The opt-in `hybrid_rotate` adapter takes a two-component evaluation-form
ciphertext and a signed slot shift. It uses the ciphertext key tag and the
OpenFHE automorphism index to select the rotation key. The resident session
uploads `c0`, `c1`, and the active key digits, then runs the full rotation
graph before downloading the two output components. The original ciphertext
is read-only, and the result carries its metadata.

`hybrid_rotate_many` accepts a list of shifts for one ciphertext. It uploads
the two input components once and prepares the digits of `c1` once. For
each nonzero shift it uploads the corresponding key, runs the rotation
graph, and downloads the result. Outputs follow request order. A zero
shift returns an unchanged clone and needs no key. The adapter checks all
requested key entries before opening the session and returns the batch only
after it closes successfully.

The digit decomposition is private to the batch and lives in that session.
Downloading each completed result releases its temporary buffers before the
next shift. The session's configured operation and memory limits apply to
the batch.

## 2. Names, levels, and tower order

Let M be the full context's Q-tower count, L the current ciphertext's active
Q-tower count, K the P-tower count, and D the configured large-digit count.
The active basis is an ordered prefix of Q:

\[
Q_\ell=\prod_{i=0}^{L-1}q_i,\qquad
P=\prod_{j=0}^{K-1}p_j,\qquad
\alpha=\left\lceil\frac{M}{D}\right\rceil,\qquad
\beta_\ell=\left\lceil\frac{L}{\alpha}\right\rceil.
\]

The source also caps the active digit count at the configured partition count.
For valid active prefixes this does not alter the formula above. **α belongs
to the full context; do not recompute it from L.** The last active digit may
be shorter than α, including when only part of the first digit remains. See [`PrecomputeCRTTables`][partitions] (full-context digit width) and [`EvalKeySwitchPrecomputeCore`][digits] (active digit count).

| Object | Tower order | Representation |
|---|---|---|
| Input component | q₀ … qₗ₋₁ | Evaluation, bit-reversed within each tower |
| Digit d's source | q at indices dα … min((d+1)α,L)−1 | Evaluation, then coefficient |
| Digit d's complement | Other active Q towers in order, then p₀ … pₖ₋₁ | Coefficient, then evaluation |
| Assembled digit | Active Q prefix, then all P | Evaluation |
| Stored key pair for digit d | Full Q, then all P | Evaluation |
| Each MAC output | Active Q prefix, then all P | Evaluation |
| Each ModDown output | Active Q prefix | Evaluation |

Here L is a **tower count**, not the ciphertext's public `GetLevel()` value.
Derive it from the actual element parameters; the [D9 proposal](device-backend-contract.md) keeps these metadata
consistent. Every tower retains its exact OpenFHE modulus and root.

## 3. Why approximate CRT must keep the unreduced sum

For a digit's actual source basis \(B=\prod_i b_i\), define
\(\widehat B_i=B/b_i\). At coefficient index r, the implementation computes:

\[
t_i=[x_i\widehat B_i^{-1}]_{b_i},\qquad
S=\sum_i t_i\widehat B_i,\qquad
\widetilde x_m=[S]_m.
\]

The Chinese Remainder Theorem (CRT) combines residues under different
primes. Here brackets mean “take the remainder from 0 to modulus−1.”
The x_i are coefficient residues in the source towers. Each destination
prime m belongs to the complement: the other active Q primes and all P primes. **There is no reduction of S modulo B**
before reducing it modulo m. In general:

\[
S=x+\kappa B,\qquad 0\le x<B,\qquad
[S]_m\ne[x]_m.
\]

[`ApproxSwitchCRTBasis`][basis] implements this sum using the precomputed hat inverses,
hat residues, and modular multiplication/accumulation. Our test independently
forms the full unreduced sum with arbitrary-precision `BigInteger` arithmetic;
it does not read those conversion tables to compute its expected answer.

Apply this formula to coefficients, so inverse-transform the source digit
first. Then forward-transform each newly created destination tower with its
own root. Copy the original digit evaluation towers into the remaining
positions. Evaluation positions under different roots are not the same
coefficient; applying this CRT formula to them directly would give a
different result.

<details markdown="1">
<summary>Read the digit’s coefficient → complement → evaluation sequence</summary>

[OpenFHE · `keyswitch-hybrid.cpp:346–353`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L346-L353)

```cpp
partsCt.SetFormat(Format::COEFFICIENT, threads);
auto partsCtCompl = partsCt.ApproxSwitchCRTBasis(cryptoParams->GetParamsPartQ(part),
                                                 cryptoParams->GetParamsComplPartQ(sizeQl - 1, part),
                                                 cryptoParams->GetPartQlHatInvModq(part, sizePartQl - 1),
                                                 cryptoParams->GetPartQlHatInvModqPrecon(part, sizePartQl - 1),
                                                 cryptoParams->GetPartQlHatModp(sizeQl - 1, part),
                                                 cryptoParams->GetmodComplPartqBarrettMu(sizeQl - 1, part));
partsCtCompl.SetFormat(Format::EVALUATION, threads);
```

The first format conversion is on the digit; the second is only on its newly constructed complement.

</details>


This contract uses **WITH_REDUCED_NOISE=OFF**. The centered-conversion branch
selected by that build option is different and is outside this fixture matrix.

## 4. A reduced level changes key addresses

A key keeps all M Q towers followed by K P towers. A ciphertext digit contains
only L Q towers followed by those same K P towers. For active-array index i:

\[
\operatorname{keyIndex}(i)=
\begin{cases}
i,&i<L,\\
i+(M-L),&i\ge L.
\end{cases}
\]

For the fixture **M=5, α=3, K=3**, reducing to L=4 gives:

| Array | Tower positions |
|---|---|
| Active digit | q₀, q₁, q₂, q₃, p₀, p₁, p₂ |
| Full key indices used | 0, 1, 2, 3, 5, 6, 7 |
| Full key index skipped | 4, the dropped q₄ |

Index 4 in the active digit is p₀, while index 4 in the key is q₄.
Using the same flat index for both silently reads the wrong key tower when
unchecked multiplication is used. See [`EvalFastKeySwitchCoreExt`][key-offset] for the exact `i + delta` selection. The diagnostic key gives every digit,
tower, and evaluation position a distinct deterministic value to expose this.

<details markdown="1">
<summary>Read reduced-level key addressing and B/A accumulation</summary>

[OpenFHE · `keyswitch-hybrid.cpp:409–418`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L409-L418)

```cpp
for (uint32_t i = 0; i < sizeQlP; ++i) {
    const auto idx = (i >= sizeQl) ? i + delta : i;
    auto& r0 = result[0].GetAllElements()[i];
    auto& r1 = result[1].GetAllElements()[i];
    for (uint32_t j = 0; j < limit; ++j) {
        const auto& cji = (*digits)[j].GetElementAtIndex(i);
        r0.MultAccEqNoCheck(cji, bv[j].GetElementAtIndex(idx));
        r1.MultAccEqNoCheck(cji, av[j].GetElementAtIndex(idx));
    }
}
```

Here `delta` is M−L. The first result uses B and the second uses A, with the same corrected key index.

</details>


<div data-hybrid-explorer>
<label for="hybrid-level"><strong>Explore the active level</strong></label>
<p>Choose the number of remaining Q towers in the executable fixture.</p>
<select id="hybrid-level" aria-label="Active Q tower count"><option value="5">5 Q towers</option><option value="4">4 Q towers</option><option value="3">3 Q towers</option><option value="2">2 Q towers</option><option value="1">1 Q tower</option></select>
<div data-hybrid-layout aria-live="polite"></div>
</div>
<script defer src="assets/hybrid-graph.js"></script>

## 5. Two MACs, then two ModDowns

For digit evaluation array d and key arrays A and B, each active tower m and
bit-reversed evaluation coordinate k compute:

\[
Z_{0,m,k}=\left[\sum_d D_{d,m,k}B_{d,\operatorname{keyIndex}(m),k}\right]_m,
\]
\[
Z_{1,m,k}=\left[\sum_d D_{d,m,k}A_{d,\operatorname{keyIndex}(m),k}\right]_m.
\]

[`EvalFastKeySwitchCoreExt`][mac] returns these two QlP arrays. The multiplication is
pointwise; there is no NTT inside the MAC loop. Each product and sum is reduced modulo its tower prime, so stored values
remain between 0 and that prime minus one. The evaluation key already supplies the gadget scaling:
in private-to-private generation, its old-secret term is P times the old
secret on that digit's Q towers, and zero on its other towers. Do not add an
extra global twist or a guessed CRT/gadget multiplier to the digits. The [`KeySwitchGenInternal`][key-gen] private-to-private branch shows the `PModq[i] * soi` term only within that digit’s Q interval.

For each accumulated array Z, extract and inverse-transform its P towers:

\[
u_j=\operatorname{INTT}_{p_j}(Z_{p_j}),\qquad
\widehat P_j=P/p_j,
\]
\[
R_i=\left[\sum_j [u_j\widehat P_j^{-1}]_{p_j}\widehat P_j\right]_{q_i},
\]
\[
Y_{q_i}=\left[(Z_{q_i}-\operatorname{NTT}_{q_i}(R_i))
[P^{-1}]_{q_i}\right]_{q_i}.
\]

Read these equations in order: inverse-transform the P towers to get u,
convert those coefficient residues to a correction R under Q, then transform
R, subtract it from Z, and multiply by the modular inverse of P. This is
the **exact order** in the selected CKKS source. Its noise scale is 1, so it
passes t=0 and skips factors used by the separate BGV encryption scheme.
These steps use integer modular arithmetic, with no floating-point rounding. Calling this
“division by P” does not authorize replacing its approximate representative
with a canonical or centered CRT representative, or with a generic rounding rule.

Follow [`ApproxModDown`][mod-down] for P-tower INTT and basis conversion. Its final Q loop is:

<details markdown="1">
<summary>Read the final Q correction and P-inverse scale</summary>

[OpenFHE · `dcrtpoly-impl.h:1047–1053`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L1047-L1053)

```cpp
for (uint32_t i = 0; i < sizeQ; ++i) {
    // Multiply everything by t mod Q (BGVrns only)
    if (t > 0)
        partP.m_vectors[i] *= t;
    partP.m_vectors[i].SetFormat(Format::EVALUATION);
    ans.m_vectors[i] = (m_vectors[i] - partP.m_vectors[i]) * PInvModq[i];
}
```

For this CKKS path t=0, so the BGV-only multiplication is skipped. The correction is forward-transformed before subtraction and multiplication by P-inverse.

</details>


**Accumulate before ModDown.** Moving ModDown inside the digit sum changes
carry/correction terms. A simple scalar illustration with q=97 and P=17 is
\(\operatorname{Down}(16)=0\), \(\operatorname{Down}(1)=0\), but
\(\operatorname{Down}(17)=1\). This is a modular-arithmetic example, not a
small polynomial fixture. The full-size test also explicitly checks that the
wrong per-digit reduction order produces different arrays.

## 6. Which wrapper calls which graph?

| Entry point | Result and caller obligation |
|---|---|
| [`EvalKeySwitchPrecomputeCore`][digits] | β active digit arrays in QlP; reusable for hoisted operations with compatible parameters |
| [`EvalFastKeySwitchCoreExt`][mac] | Two QlP MAC arrays; reduction is deferred |
| [`EvalFastKeySwitchCore`][fast-core] | Extended MAC followed by ModDown of both arrays |
| [`KeySwitchCore`][core] | Precompute followed by the fast core; two Q contributions |
| [`KeySwitchInPlace`][in-place] with two components | Add B contribution to c₀; **replace** c₁ with the A contribution |
| [`KeySwitchInPlace`][in-place] with three components | Add B to c₀ and A to c₁; discard c₂ |
| [`RelinearizeInPlace`][relinearize] | Switch each component from index 2 using the corresponding evaluation key, accumulate into c₀/c₁, then resize to two |
| [`EvalRotate` Hybrid core][rotate-core] | Accumulate B and A in QP, add P·c₀ to B, permute both channels, then ModDown |

For the in-place wrapper:

\[
c'_0=c_0+Y_0,\qquad
c'_1=\begin{cases}Y_1,&\text{two-component input},\\c_1+Y_1,&\text{three-component input}.\end{cases}
\]

D8 executes the two- and three-component key-switch cases. The opt-in
relinearization fixture exercises three- and four-component ciphertexts
from an encrypted square and cube using OpenFHE-generated multiplication keys.

### Why rotation permutes the QP arrays before ModDown

For a rotation, let \(B\) and \(A\) be the two QP outputs of the Hybrid
multiply-accumulate on the digits of \(c_1\). Let \(P\) be the product of the
special primes and \(\sigma_k\) the substitution \(X\mapsto X^k\), where \(k\)
is the odd automorphism index for the requested slot shift. OpenFHE computes

\[
c'_0 = \operatorname{ModDown}(\sigma_k(B+P c_0)),\qquad
c'_1 = \operatorname{ModDown}(\sigma_k(A)).
\]

In each active Q tower, the rotation kernel multiplies the selected value
of \(c_0\) by \(P\bmod q_i\) before adding it to the matching entry of \(B\).
Here \(q_i\) is the prime for that tower. On P towers the added term is zero.
The kernel uses the same bit-reversed evaluation order as the NTT, so an
automorphism gathers one entry per output and tower. Keeping this order of
operations preserves OpenFHE's approximate basis conversion semantics.

### Delayed QP operations are distinct from digit extension

[`KeySwitchExt(ciphertext,addFirst)`][ext] multiplies the retained Q evaluations by P
and appends **zero P towers**. It does not approximate-lift the original
ciphertext into P. If `addFirst=false`, its entire first component is zero.
[`KeySwitchDown`][down] reduces both accumulated QP components; [`KeySwitchDownFirstElement`][down-first]
reduces only the first. The test checks both addFirst settings and delayed
addition of a QP MAC result before reduction.

The pinned CKKS [`EvalFastRotationExt`][rotation] has another ordering requirement: it
computes the extended MAC, optionally adds P times c₀ on the Q towers, then
applies the automorphism to **both QP components**. Reduction is deferred.
The host fixtures compare the single-rotation output with `EvalRotate`
and the batched output with `EvalFastRotation` at two levels. CUDA
verification is queued with the same fixture.

## 7. Full-size fixture and evidence

The deterministic fixture uses FIXEDMANUAL CKKS with multiplicative depth 4,
first modulus size 60, scaling modulus size 50, two large digits, and the fixed
ring dimension. It produces **five Q towers and three P towers**.

| Tower | Modulus | Primitive root |
|---|---:|---:|
| q₀ | 1152921504606584833 | 18043022392882 |
| q₁ | 1125899902124033 | 15995550378 |
| q₂ | 1125899911168001 | 21670117260 |
| q₃ | 1125899903827969 | 938640682 |
| q₄ | 1125899908022273 | 6511788946 |
| p₀ | 1152921504598720513 | 800790938143 |
| p₁ | 1152921504597016577 | 17749908910371 |
| p₂ | 1152921504595968001 | 11469071954203 |

The configuration requests 50 scaling bits, but q₂ and q₄ are 51-bit primes
just above the power-of-two boundary; q₁ and q₃ are 50-bit. All P towers and
q₀ are 60-bit. Use the exact table rather than inferring widths from the knob.

These exact parameters are asserted in the executable. Pattern generation and
diagnostic key generation use fixed integer formulas in that source file.
The diagnostic key uses predictable patterns to make wrong addresses easy
to detect. It is **not a cryptographic evaluation key**. A separate pair
of actual generated secret keys supplies a real key-switching key; its fixed
arrays are shared by all comparisons in that run. Random key generation is
not compared across separate runs.

| Cases | Coverage |
|---|---|
| L=5,4,3,1 × four input patterns | Full level, partial last digit, exact digit boundary, partial first digit |
| Zero, all q−1, monomial x¹⁷, deterministic dense residues | Zero path, bounds, closed-form coefficient structure, tower-distinct data |
| Actual generated key at L=5 and L=4 | Same exact graph with real cryptographic key arrays |
| Intermediate states | Digit INTT, complement CRT and NTT, digit assembly, both MACs, P INTT, correction CRT and NTT, final scale |
| Composition and wrappers | Fast/full core equality, input immutability, two/three-component update, delayed QP path |
| Negative alternatives | Canonical-lift substitution, missing P-key offset, per-digit ModDown |

### Broader offline parameter checks

The separate `--parameter-matrix` gate changes the prime settings and the
number of towers grouped into each digit. This catches assumptions that can
pass with the original five-Q, α=3 example alone. Every polynomial still has
65,536 coefficients and every context starts with five Q towers.

| Scaling / first-prime settings | Digit group size α | Active Q counts |
|---|---:|---|
| 30 / 31 bits | 2 | 1 through 5 |
| 50 / 60 bits | 1 | 1 through 5 |
| 59 / 60 bits | 3 | 1 through 5 |

These are configuration settings; the log prints the exact Q/P primes and
roots. OpenFHE 1.6.1 with 64-bit native integers requires a scaling-size
setting below 60, so the upper-width case uses 59.

The 15 diagnostic cases use tower-distinct dense data with zero, one and
q−1 boundary entries. Six more cases use actual generated evaluation keys
at one and five active Q towers. All 21 compare the digit arrays, both QP
accumulators, final contributions and transactional two/three-component
updates against OpenFHE. The independent BigInteger calculation still checks
the intermediate conversion steps. Both the core adapter and ciphertext
wrapper run at every tested level.

Run `ntt_openfhe_hybrid --parameter-matrix` for the host check. The matching
`resident_cuda_hybrid_parameter_matrix` CTest passed on both RTX 4080
schedules with 209,059,840 residue comparisons each. This supplements the
original fixtures. Broader encrypted-operation and production coverage
remain open.

The [original D8 record](journal/2026-11-11.md) used Linux x86_64, GCC 14.2,
Release, NativeInteger 64 and OpenMP off: **18 cases and 117,571,584 residue
comparisons passed**, along with the **15 then-registered CTests**. Later
adapter fixtures add encrypted key switching, relinearization and rotations;
see the [November 26 record](journal/2026-11-26.md). The reduced-level fixture
found 524,288 residues that distinguish the wrong per-digit reduction order.

Every comparison checks all 65536 entries of every involved tower, plus
modulus/root order and outer/child format. To observe an intermediate array, the test calls the corresponding public
OpenFHE operation separately. It does not modify OpenFHE to inspect hidden
state. A further comparison checks that the complete core produces the
same result as the independent step-by-step calculation.

Run the opt-in gate after [installing pinned OpenFHE](../scripts/openfhe_setup.sh):

```sh
cmake -S . -B build/openfhe-compat/ntt-build \
  -DCMAKE_BUILD_TYPE=Release -DNTT_ENABLE_OPENFHE_COMPAT=ON \
  -DCMAKE_PREFIX_PATH="$PWD/build/openfhe-compat/install"
cmake --build build/openfhe-compat/ntt-build -j
ctest --test-dir build/openfhe-compat/ntt-build \
  -R 'openfhe_' --output-on-failure
```

The Hybrid gate links OpenFHE PKE in addition to core. The standalone build
still has no OpenFHE dependency. The setup script already builds all modules.

## 8. Work counts and the next boundary

For one core call, counting transforms per tower rather than per launch, derived from
[digit precomputation][digits] and the two [ApproxModDown calls][fast-core]:

\[
\begin{aligned}
\text{Digit INTTs}&=L,\\
\text{Complement NTTs}&=\beta_\ell(L+K)-L,\\
\text{ModDown INTTs}&=2K,\\
\text{ModDown NTTs}&=2L.
\end{aligned}
\]

At M=L=5, K=3, α=3, β=2, this is **11 inverse and 21 forward NTTs**.
At L=4 it is 10 inverse and 18 forward. These are logical counts from the
source graph, not GPU launch counts or measured performance.

With 8-byte residues and N=65536, the assembled digits request
\(8N\beta_\ell(L+K)\) bytes and the two QP accumulators request
\(16N(L+K)\) bytes. Each is **8 MiB** at full fixture level. Keys, temporary
coefficient buffers, parameters, allocator overhead, and simultaneous lifetime
choices are additional. [D9 specifies the proposed lifetimes](device-backend-contract.md#7-budget-the-hybrid-lifetimes);
an implementation and allocation measurements are still needed before claiming
a peak-memory bound.

D8 freezes this source graph and the exercised array boundary.
[D10's ADR](architecture-decision.md) accepts it together with the
[D9 device/buffer/stream/cache design](device-backend-contract.md), closing P1's
architecture gate while leaving runtime implementation and native validation open.
P4/P6 must broaden base-conversion and cryptographic fixtures across the
production parameter/level/key matrix. The current prototype does not close
native Hybrid acceptance, performance or production integration gates.

## Pinned source references

- [Hybrid key generation][key-gen] and [ordinary/delayed core][hybrid].
- [ApproxSwitchCRTBasis and ApproxModDown][basis].
- [Full-context partition construction][params].
- [Relinearization and ciphertext component accumulation][relinearize].
- [CKKS extended fast rotation ordering][rotation].

[hybrid]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L203-L420
[basis]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L938-L982
[params]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemerns/rns-cryptoparameters.cpp#L88-L134
[relinearize]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemebase/base-leveledshe.cpp#L315-L329
[rotate-core]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemebase/base-leveledshe.cpp#L382-L452
[rotation]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-leveledshe.cpp#L595-L649

[core]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L295-L298

[digits]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L300-L366

[fast-core]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L368-L387

[mac]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L389-L421

[key-offset]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L398-L418

[key-gen]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L58-L135

[in-place]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L203-L215

[ext]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L217-L244

[down]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L246-L274

[down-first]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L276-L293

[mod-down]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/lattice/hal/default/dcrtpoly-impl.h#L1020-L1055

[partitions]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemerns/rns-cryptoparameters.cpp#L88-L134

[complement]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemerns/rns-cryptoparameters.cpp#L281-L313
