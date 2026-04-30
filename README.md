# Research Defect Mass Artifacts

This repository contains companion computational artifacts for the preprint
*Defect Mass in Abelian Fourier Sampling: Residual Signal Bounds, Engineering
Bit Budgets, and QROM Proof Obligations*.

The artifacts currently provided are finite CAS-style checks for the paper's
residual Fourier-mass accounting identities. They are intended to make the
finite algebra in the paper reproducible and inspectable.

## Contents

```text
cas/
  defect_mass_abelian_fourier_sampling_qrom_v32_cas.py
  defect_mass_abelian_fourier_sampling_qrom_v32_cas_output.txt
```

The Python script checks representative finite instances over small groups,
residue rings, finite distributions, toy residual channels, phase labels, and
ML-DSA parameter arithmetic. The output file records a successful run of the
same script.

## What the CAS Checks Cover

The script exercises the finite identities used by the paper, including:

- carry cocycles, gauge changes as coboundaries, and non-splitting of
  `Z/p^2 Z -> Z/p Z`;
- equality between defect collision probability and annihilator-supported
  Fourier mass in finite cyclic examples;
- cancellation of inter-coset collisions from the useful `H^perp` channel;
- trivial-character subtraction and the nontrivial variance identity
  `NT_H = CP_H - CP_G`;
- static random-oracle relabeling second moments and nontrivial-mass scaling;
- abort-label collision and nontrivial-mass variance formulas;
- quantum side-information Gram identities and pairwise-overlap bounds;
- examples showing that reduced mixed states alone do not determine residual
  Fourier mass without a certified joint coupling or Gram bound;
- random phase-kickback second-moment checks;
- retained transcript obstruction checks;
- local no-wrap flatness of carry cocycles;
- accept-conditioned branch normalization and branch-weighted residual
  accounting;
- bit-budget arithmetic for measured-restart and conditional marked-event
  interpretations;
- residual-certificate loss allocation, including the convention that an
  imported global QROM loss is charged once rather than duplicated across
  branches;
- ML-DSA `z`- and `r0`-window pass counts, local no-wrap inequalities, raw
  abort collision exponents, zero public-abort nontrivial mass in the
  coset-uniform abort model, and external residual exposure-debit arithmetic.

## Security Scope

These checks are algebraic sanity checks. They are not cryptographic security
proofs for any named scheme, and they do not establish concrete hardness.

In particular, the CAS artifacts do not verify adaptive QROM extraction,
measure-and-reprogram arguments, compressed-oracle recording, online
extractability, state repair, quotient-stripping hardness, or implementation
side-channel resistance. The random-oracle and phase-label checks are static
second-moment identities for already exposed residual channels; they are not a
replacement for a protocol-specific QROM proof.

For quantum side information, the checked mass depends on the actual joint
residual state, isometry, Stinespring coupling, or a certified Gram/overlap
bound. Marginal reduced density matrices alone are not sufficient certificate
data.

The ML-DSA calculations are included as a negative-control example for the
framework. They are not a same-key security-degradation estimate for ordinary
ML-DSA signatures. Under the clean public interface analyzed by the paper,
rejected candidates are discarded and the idealized coset-uniform abort atom
has zero useful nontrivial residual mass. Any timing, retry-count, fault,
cache, power, retained-rejection, or other side channel must be modeled as a
separate residual observable and recomputed jointly.

## Running the Checks

Use Python 3:

```sh
python3 cas/defect_mass_abelian_fourier_sampling_qrom_v32_cas.py
```

The script uses exact arithmetic for the finite checks and imports SymPy for
the ML-DSA arithmetic and symbolic/rational sanity checks. If SymPy is not
installed in the active interpreter, install it in a local virtual environment
or run in an environment where SymPy is already available.

A successful run ends with:

```text
All finite CAS checks passed. These are algebraic sanity checks, not a QROM extraction proof.
```

## License

The repository is distributed under the MIT License.
