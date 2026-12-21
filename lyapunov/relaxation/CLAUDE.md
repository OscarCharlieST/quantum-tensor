# CLAUDE.md — lyapunov/relaxation

## Claude's role here: supervisory and executing, NOT writing core code

**This is a firm working arrangement, set by the user (2026-10-21). Keep to it.**

- The user writes the core modules themselves (`response_me.py`,
  `tangent_hamiltonian_me.py`, `tangent_hamiltonian_inf_me.py`,
  `relaxation_scan_me.py`, and any new module in this folder). Claude does
  **not** write, rewrite, refactor or "fix" them, even when a bug is obvious.
- Claude's job is to:
  - review the user's code;
  - test-run it;
  - design and run experiments;
  - estimate run times before starting anything long;
  - report results and judgement calls.
- **Bugs get reported with the line and the fix, not applied.**
- All of Claude's own scripts, runs, data and plots go in the session
  scratchpad, never in the repo. They import the user's modules; when a
  module can't currently be imported (for example a broken `__main__`
  guard), use a scratchpad copy and say so.
- Edit repo files only when the user explicitly asks for that specific
  change. This CLAUDE.md is the standing exception: the user permits it.
- Why: the user finds this most productive. They want to own and
  understand every line of the method, and they use Claude as a reviewer,
  test harness and experiment runner.

## Results discipline

**System size (user, 2026-12-14): quantitative results are at L = 201, with
L = 101 as the convergence check. L = 51 is for feasibility tests only;
don't quote L = 51 D values as results.**

Don't jump to conclusions from a single good-looking curve. A D estimate
counts only after convergence and scaling have been checked in **every**
direction, each reported separately:

| axis | what to check |
|---|---|
| q (i.e. L, n) | Γ(q) ∝ q², i.e. a constant Γ/(2 sin q/2)² across modes n = 1, 2, 3… Compare modes **within one seed** (see "Seed systematic") |
| χ | the estimate stops moving with bond dimension |
| Lanczos steps m | truncating the coefficients (m vs ~0.7m) leaves C(t) unchanged over the plotted window |
| null-space completion | several noise seeds; quote the seed-to-seed σ, not two-seed agreement |
| β-build | different β at fixed βJ ≪ 1 should agree; a disagreement is a method systematic, not physics. At β ≳ 1, also check the build step count |
| Schmidt floor | the 4th Schmidt value must sit clearly above double-precision rounding (~3e-16); see "β window" |
| time window | a plateau over a range, not a peak |

An η-smearing peak, or any finite-q hump, is not a D estimate. Only a
plateau is. Quote the fitted Γ/s2 over [100, 500], not the early-time
D_inst, which moves with χ.

## Things established (don't re-derive)

All runs below: Leviatan couplings, n = 1, m = 1000, t ≤ 500, unless
stated. The scripts, data and plots behind these results (including the
Lanczos implementation) lived in session scratchpads that have since been
cleared (checked 2026-11-05); these notes are the only surviving record.

- **Couplings.** The Leviatan et al. model (arXiv:1702.08894) in this
  repo's Pauli convention is `J = 0.25, h = 0.125, g = -0.2625`. See
  README "Default parameters". `ops.tilted_ising`'s own defaults are a
  different model.
- **Finite-q estimator.** The raw running integral ∫₀ᵗ C_JJ / χ equals
  (Γ/s2)·C_hh(q,t), so it decays at finite q. What plateaus is
  `D(t)/C_hh(q,t) = Σ ω w sin(ωt) / (s2 Σ w cos(ωt))`, with
  s2 = (2 sin q/2)². Unreliable once C_hh < ~0.1.
- **Why the null completion matters (mechanism).** At small β only 2–5
  Schmidt values per bond are physical. The remaining bond states are an
  arbitrary orthonormal completion that ψ does not fix. The tangent basis
  |L_l⟩ ⊗ V|σ⟩ ⊗ |R_r⟩ runs over *all* bond states, so the completion
  sets much of the space H_tan acts on: it is the bath that
  x = P h_q ψ relaxes into. Singular vectors of degenerate (zero) singular
  values rotate by O(1) under any perturbation, so a 1e-14 change to the
  tensors changes the tangent space completely while leaving ψ unchanged.
  There is no 1/s blow-up in this construction; the sensitivity is purely
  this rotation. Small but *resolved* Schmidt values (gap above rounding)
  are pinned by the state and are seed-independent.
- **Noise: use `inf_T_thermofield(noise=1e-14)` with a fixed seed**
  (2026-10-23). With fixed seed and noise the build is bit-reproducible:
  an independent rebuild matched exact diagonalisation to 1e-13.
  - `noise=0` gives a structured completion (the padding zeros survive the
    build): fewer modes, coherent oscillations, frozen weight. Its
    ‖H_asym ψ‖ floor depends on the build: 1e-8 at L = 32, χ = 8; 5e-12
    at L = 24, χ = 32.
  - ‖H_asym ψ‖ ≈ 4.6 × noise down to the build floor (~2e-12 at
    β = 0.05). All of it lies in the tangent space (‖P H_asym ψ‖ equals
    ‖H_asym ψ‖). Swap-symmetrising the noise does not help: swap symmetry
    means M = Mᵀ, while annihilation by H_asym needs [H, M] = 0.
  - Amplitude scan (L = 101, χ = 32, β = 0.05, same seed direction):
    Γ/s2 = 0.480, 0.419, 0.450 at noise 1e-14, 1e-12, 1e-10 (no trend,
    within the seed spread); 0.260 at 1e-8 and ~0.13, oscillating, at
    1e-6. **Noise ≥ 1e-8 corrupts the result.**
- **Seed systematic** (the dominant error at β ≲ 0.25).
  - L = 101, β = 0.05, noise 1e-14, fitted Γ/s2:
    - χ = 28: 0.391, 0.435 (2 seeds);
    - χ = 32: 0.454 ± 0.043 (5 seeds, range 0.40–0.49);
    - χ = 48: 0.445 ± 0.025 (5 seeds, range 0.42–0.48).
  - Seeds agree to ~2.5% up to t ≈ 150, then fan out. At χ = 48 the late
    spread grows more slowly than at χ = 32. This is suggestive only
    (F-test p ≈ 0.16 with 5 + 5 seeds).
  - The seed offset is **correlated across modes**. At L = 201, seed 1
    gives 0.498 / 0.505 for n = 1 / 2 and seed 2 gives 0.454 / 0.453. Each
    completion acts like a slightly different effective model; within a
    seed, Γ ∝ q² holds to ≤ 1.5%.
  - The spread collapses as more Schmidt values become physical:
    σ = 0.043, 0.021, 0.014, 0.002 at β = 0.05, 0.25, 0.5, 1.0.
- **χ threshold.** At L = 101, β = 0.05, C_hh freezes (an oscillation of
  period ~80, N_eff(J) ≈ 13–24) at χ = 16, 20, 24, and relaxes
  (N_eff ≈ 65–70) at χ = 28, 32, 48. The jump is sharp, with no
  intermediate regime. Same at L = 201 (χ = 16 frozen, χ = 32 relaxes).
  The physical Schmidt content is identical throughout, so the threshold
  is a property of the tangent space. χ = 28 is the minimum; χ = 32 is the
  working default; χ = 48 is tighter but costs ~2.5× more.
- **Finite L at fixed q.** L = 201, n = 2 (the same q as L = 101, n = 1)
  lies inside the L = 101 five-seed band. No finite-L effect is resolvable
  beyond ±0.04. *Superseded at β = 0.01 (2026-12-03, see "q-scan at the
  Leviatan point"):* with 4 seeds at L = 101 and 2 at L = 201 the gap is
  0.04 at about 3σ, with L = 101 above.
- **β window and the Schmidt floor** (L = 101, χ = 32, noise 1e-14).
  - The Schmidt values scale as s2 ∝ β, s3 ∝ β², s4 ∝ β⁴.
  - Γ/s2 is flat at 0.38–0.45 for β = 0.002 to 0.25. Fourteen states give
    **D ≈ 0.43 ± 0.03 (1σ)**.
  - At β = 0.001, s4 falls to the rounding floor (~3e-16) and Γ/s2 jumps
    to 0.63 ± 0.03. This is a precision artefact: physically D cannot
    change between β = 0.001 and 0.002.
  - So the infinite-temperature estimate is valid only where s4 is
    resolved, β ≳ 0.002 at these couplings. Why the fourth sector in
    particular matters is not understood.
- **Build steps at β = 0.01** (2026-12-02; L = 101, χ = 32, seed 42, n = 1,
  m = 500, Γ/s2 fitted over [100, 230]).
  - 100 and 200 steps agree: Γ/s2 = 0.4065 vs 0.4110, and max |ΔD(t)| =
    0.008 for t ≥ 20. That is inside the seed σ.
  - **50 steps is wrong:** Γ/s2 = 2.97, with D(t) still climbing (1.2, 2.0,
    3.5 at t = 50, 100, 200).
  - The state-level metrics don't show this: 1 − F ≤ 4e-8 between all
    three states, and s1–s4 agree to ≤ 4%.
  - The difference is in the tail. At 50 steps, Schmidt values 5–32 sit
    at 2e-14 to 3e-15, near the noise = 1e-14 seed level. At 100 and 200
    steps they sit flat on the rounding floor (3e-16 and 1.5e-16).
  - So the build must run long enough to wash the seed noise out of the
    padded directions. The tail's *floor value* (3e-16 vs 1.5e-16)
    doesn't matter.
  - Diagnostic before any Lanczos: the Schmidt tail beyond s4 should be
    flat at ≲ 1e-15. Whether 100 steps is enough at larger χ or L is
    untested.
  - "Beyond s4" is specific to the Leviatan point. At the DAOE couplings
    (J, h, g) = (1, 0.9045, 1.4), β = 0.01, χ = 48, 100 steps
    (2026-12-06): s1–s5 = 1, 5.0e-3, 8.4e-8, 4.2e-10, 1.4e-13, identical
    across seeds, so s5 is physical. s6–s16 are seed dependent
    (5e-14 → 1e-14), then a flat plateau at 4–6e-15 that also differs by
    seed: the 50-step failure signature, so 100 steps is too few here.
    The real test is that the tail past the seed-independent values sits
    on the rounding floor.
- **L = 201, χ = 64, β = 0.01** (2026-12-02; 200 build steps, n = 1,
  m = 600, noise seeds 42, 7, 13, 21; states and responses are in
  RUN_DIR with steps-tagged names).
  - **Γ/s2 = 0.385 ± 0.004 (1σ, 4 seeds)**, fitted over [100, 270].
  - D(t) is flat to ±0.005 from t = 50 to 250 in every seed.
  - Cutting the Lanczos coefficients to 0.7m leaves C unchanged to
    ≤ 3e-13 for t ≤ 190.
  - Comparisons:
    - χ = 32 at L = 201 (seed 42, 100 steps): 0.397.
    - The L = 101 χ = 32 band: 0.43 ± 0.03.
  - The seed-to-seed σ at χ = 64 is about 8× smaller than the χ = 32
    spread.
  - Builds took 2.0–2.1 h at 200 steps with 4 in parallel. Lanczos ran
    at 9.7 s/step.
  - The s5+ tail median was 1.3e-16, and s1–s4 are identical to the
    L = 101 χ = 32 values.
  - **Not converged in χ** (2026-12-03). χ = 48 with the same seeds,
    steps and m gives 0.396 ± 0.005.
    - The paired difference χ64 − χ48 is −0.011 ± 0.003 (σ over 4
      seeds); all four seeds move down by 0.008–0.015.
    - χ = 32 (0.397) agrees with χ = 48, so the sequence 32 → 48 → 64 is
      not monotone-smooth and can't be extrapolated yet.
    - χ = 48 D(t) drifts up by about 0.01 over t = 50–250, while χ = 64
      stays flat.
    - For seed 42, χ = 32 and χ = 48 track each other's D(t) to about
      0.003 out to t = 230, and both drift up.
    - χ = 64 is already lower by 0.004–0.006 at t = 50, and the gap grows
      to about 0.015. So the χ effect is not only at late times. The
      4-seed bands overlap before t ≈ 100 only because the seed scatter
      there is comparable to the gap.
    - Γ/s2 over [50, 120], 4-seed mean: 0.392 (χ = 48) vs 0.386
      (χ = 64).
    - Script: `l201_chi_compare32.py` (scratchpad).
    - Seed rank order is the same at both χ (13 highest, 7 lowest at 48;
      13 highest at 64).
    - χ = 48: build 55 min, Lanczos 5.8 s/step, both 4 in parallel.
    - Script: `l201_chi_compare.py` (scratchpad).
  - **Converged at χ = 64** (2026-12-05). χ = 80, same 4 seeds, 200
    steps, m = 1000 (truncated to m = 600 via the saved a, b for the
    comparison; truncation changes C by ≤ 2e-13 for t ≤ 270).
    - Fit over [100, 270]: χ = 48 / 64 / 80 give 0.396 ± 0.005 /
      0.385 ± 0.004 / 0.386 ± 0.004 (sd over 4 seeds).
    - Paired χ80 − χ64 = +0.001 ± 0.002 (sem); per seed −0.003, +0.006,
      −0.000, +0.000. Against χ64 − χ48 = −0.011 ± 0.002.
    - D(t) from m = 1000 is flat to t ≈ 450 in three seeds; seed 42
      drifts from 0.380 to 0.373 over [270, 450].
    - Build steps (2026-12-06, χ = 64, seeds 42/7/13/21, m = 600):
      400 steps gives 0.383 ± 0.011 against 0.385 ± 0.004 at 200;
      paired 400 − 200 = −0.001 ± 0.004 (sem), per seed −0.001, −0.003,
      +0.009, −0.011. Tails clean (median 1.5e-16), s2 1.26e-3 → 1.25e-3,
      C0 changes at 4e-6. Mean unchanged, but seed scatter triples, so
      longer builds decorrelate seeds rather than shift D. Build cost
      3.7 h each (4 parallel), Lanczos 8.4 s/step.
    - So the converged tangent D (χ, m, seeds, build steps) is
      **0.385 ± 0.004**. No trusted benchmark yet: see "Literature
      comparison" below. Do not compare against the recursion number.
    - χ scan at 200 steps, m = 600, same window (2026-12-05): χ = 32
      gives 0.398 ± 0.009 (4 seeds: 0.402, 0.386, 0.406, 0.399), the
      same as χ = 48. χ = 16 / 24 (seeds 42, 7) have no plateau: D(t)
      overshoots to 0.51–0.57 at t ≈ 20–25, crashes to ~0 at t ≈ 60
      and settles at 0.1–0.2. Their Schmidt tails stay at 2–5e-15
      (median), against 1.3e-16 for χ ≥ 32 at the same 200 steps, so the
      build does not wash the seed noise down below threshold either.
      Figures `Dt_` / `D_fit_chi-16-24-32-48-64-80_L_201_beta_0.01_steps_200_n_1`
      (script `chi_scan_plot.py`, scratchpad).
    - Cost (4 in parallel): build 2.7 h (63 s/step), Lanczos 13.5 s/step
      (3.75 h for m = 1000), peak memory 1.4 GB per process. Logs and
      `chi80_analyse.py` in the scratchpad; figure `chi80_check.png`.
- **Near the free-fermion line h → 0** (2026-12-03 pilot). Settings: g = −0.2625,
  β = 0.01, n = 1, χ = 32, seed 42; L = 101 / m = 500 / 100 steps, except
  h = 0.044 at L = 201 / m = 600 / 200 steps. Here H = J ZZ + h Z + g X, so
  h is the *longitudinal* field and h = 0 is the TFIM.
  - **h = 0 control vs exact Jordan–Wigner** (L = 101).
    - The tangent-space C_hh/C₀ matches the exact infinite-T free-fermion
      result to ~3e-4 up to t ≈ 110, at χ = 32 and χ = 48. That is ballistic
      dephasing with D(t) growing ∝ t: **no artificial diffusion**.
    - After t ≈ 130 it departs: the method stays at about −0.16 while the
      exact result recurs.
    - The departure is not χ (32 vs 48 agree to 2e-3) and not Lanczos (m
      truncated to 250 changes C by ≤3e-4).
    - Suspected to be tied to the crossing time L/2v ≈ 100, with
      v = 2 min(J, |g|). Untested: an h = 0 control at L = 201 would show
      whether the departure time scales with L.
    - Script: `free_fermion_check.py` (scratchpad). The ED check at L = 8
      agrees to 4e-15.
  - **Γ/s2 vs h**:

    | h | 0.044 (L = 201) | 0.0625 | 0.088 | 0.125 | 0.177 | 0.25 |
    |---|---|---|---|---|---|---|
    | Γ/s2 | ≈3.4–3.5 | 2.0–2.6 | 0.96 | 0.41 | 0.22 | 0.086 |

    - For h ≥ 0.088 the D(t) plateaus are flat and independent of the fit
      window. The local slope there is d ln D / d ln h = −2.25.
    - Over all points the slope is −2.0 to −2.2, consistent with the golden
      rule D ∝ h⁻².
    - At h = 0.0625 (L = 101), D(t) is still rising at t = 200: there is no
      plateau, so take it as a lower bound. L = 101 is too short in q and t
      there.
    - At h = 0.044 the plateau sits at about 3.5 by t ≈ 180 (an h⁻² line
      through h = 0.125 predicts 3.3).
    - Not yet checked anywhere in this scan: χ, seeds, n.
    - Script: `pilot_analyse.py` (scratchpad).
  - **Final h-scan, L = 201, χ = 48** (2026-12-03, the user's chosen
    production settings). Seed 42, n = 1, 100 steps, m = 500, except as
    noted. Fit window [170, 230]; all tail checks ≤ 3.5e-16.

    | h | 0.05 (m = 1000) | 0.075 | 0.1 | 0.125 (existing: m = 600, 200 steps) | 0.15 |
    |---|---|---|---|---|---|
    | D | 3.03 (still rising) | 1.238 | 0.684 | 0.398 | 0.305 |

    - Power law over all five points: −2.12 ± 0.06.
    - h = 0.05: D(t) goes 2.98 → 3.07 across the window. Treat it as a
      lower bound, a few % low. h = 0.025 was dropped (D q² τ ≈ 2, not
      hydrodynamic at L = 201).
    - h = 0.125 sits ~9% below the line through h = 0.1 and 0.15, giving
      local slopes −2.42 / −1.46 either side, far beyond the χ = 48 seed
      spread (~1.3%). It is the only point with different steps and m;
      untested.
    - Cost: 4 in parallel, build ~24 min, Lanczos 4.5 s/step.
    - **Matched and second-seed runs (2026-12-04; all 100 steps,
      seeds 42 and 7).**

      | h | 0.05 (m = 1000) | 0.075 | 0.1 | 0.125 | 0.15 |
      |---|---|---|---|---|---|
      | D | 2.99 ± 0.06 | 1.243 ± 0.007 | 0.674 ± 0.015 | 0.424 ± 0.007 | 0.302 ± 0.005 |

      - Added 2026-12-04: h = 0.0625 gives 1.85 ± 0.08 (seed 42 rises
        1.88 → 1.92 across the window) and h = 0.0875 gives
        0.907 ± 0.015. With all 7 points the power law is −2.10 ± 0.02.
      - **Second line, g = −0.2** (2026-12-04; same settings, m = 500 at
        every h, seeds 42 and 7, all tail checks ≤ 2.7e-16). D is 0.653,
        0.421, 0.303, 0.219, 0.167, 0.106 and 0.072 at h = 0.05–0.15. Every
        D(t) is flat over the window, and the seeds agree to ≤ 1.5%.
        - Free exponent **−2.01 ± 0.02**. Fixing the slope at −2 leaves an
          rms log-residual of 0.017, against 0.039 at g = −0.2625.
        - D·h² = 0.00166 (g = −0.2) vs 0.00696 (g = −0.2625), a ratio of
          4.2. The static factor g²/(J²+g²) explains only 1.34 of that, so
          the golden-rule I_F would have to be ~3× larger at g = −0.2,
          which is the ordered side (|g| < J).
        - The static correction −2h²/(J²+g²+h²) predicts −2.15 at g = −0.2,
          but −2.01 is measured. So the "statics explains the excess over
          −2" story works at g = −0.2625 but not at g = −0.2; I_F must
          carry h-dependence too.
        - Figure: FIG_DIR
          `D_fit_h-0.05-0.15_g-0.2625-0.2_seeds-42-7_L_201_D_48_beta_0.01_n_1_final.png`;
          script `hg_plot.py` (scratchpad).
      - Power law: **−2.10 ± 0.03**. Local slopes are −2.17, −2.13, −2.08
        and −1.85; golden-rule-plus-statics predicts −2.06 to −2.25.
      - **The h = 0.125 dip was the build-step count.** At χ = 48,
        L = 201, h = 0.125, 100 steps gives 0.4285 / 0.4185 (seeds 42 / 7),
        while 200 steps gave 0.396 ± 0.005 (4 seeds). Both use the same
        window and are flat plateaus. That is a 7% systematic, about 4× the
        seed spread.
      - So **100 build steps is not converged at χ = 48, L = 201**, unlike
        at χ = 32, L = 101, where 100 and 200 steps agreed to 1%. Whether
        the shift is uniform in h (so the exponent survives) is untested.
        The check is one 200-step run at another h.
    - Plot script: `hfinal_plot.py` (scratchpad). Figures are in FIG_DIR,
      `*_final.png`.
- **q-scan at the Leviatan point** (2026-12-03; g = −0.2625, h = 0.125,
  β = 0.01, χ = 32, 100 build steps, m = 500, plateau = mean D(t) over
  t ∈ [40, 235]). Every build passed the tail check (s5+ median ≤ 3.1e-16).
  - Plateau D by seed:

    | L, n (q) | seeds 42 / 7 / 3 / 11 | mean ± sd |
    |---|---|---|
    | 101, 1 (0.062) | 0.409 / 0.462 / 0.408 / 0.405 | 0.421 ± 0.027 |
    | 101, 2 (0.124) | 0.446 / 0.479 / 0.425 / 0.430 | 0.445 ± 0.025 |
    | 201, 1 (0.031) | 0.395 / 0.387 | 0.391 ± 0.006 |
    | 201, 2 (0.063) | 0.380 / 0.383 | 0.382 ± 0.002 |
    | 201, 3 / 4 (0.094 / 0.125) | 0.401 / 0.394 (seed 42) | |
    | 401, 1 (0.016) | 0.384 (seed 42) | |

  - At L = 101, seed 42 alone gave a rising D(q): 0.409, 0.446, 0.485, 0.521
    for n = 1–4. Fit with D0 + a|q| it extrapolates to D0 = 0.374 and looked
    like a 1D long-time-tail correction. **It is not reproducible.** Over
    n = 1–4, seed 7 rises only from 0.462 to 0.486. For n = 5–12 the window
    at m = 200–300 is too short to give a plateau.
  - **L = 101 sits above L = 201 at the same q.** At q ≈ 0.062 the gap is
    0.421 vs 0.382, and it opens at t ≈ 20–30, long before a boundary
    crossing (L/2v ≈ 100). The L = 101 D(t) curves are not stationary:
    seeds 3 and 11 relax back to ≈ 0.39–0.40 by t ≈ 200, while seed 7
    stays high. The seed spread is about 5–10× smaller at L = 201 than at
    L = 101. The mechanism is not understood.
  - **The q → 0 limit, taken from L ≥ 201 only** (7 runs, q ≤ 0.125): no
    q-dependence is resolvable. Fitting D0 + a q gives a = 0.09 ± 0.10 and
    D0 = 0.385 ± 0.008; the mean is **0.389 (sd 0.008)**. This agrees with
    the L = 201 χ = 64 value of 0.385 ± 0.004. Since the χ = 48 vs 64 gap at
    L = 201 (0.011) is about the χ = 32 seed spread, part of it may be
    completion noise rather than χ.
  - Practical rule: at β = 0.01, use L ≥ 201 and at least 2 seeds for any D
    quoted to better than 10%. q-dependence measured at L = 101 is not
    hydrodynamic information.
  - Scripts (scratchpad): `qscan_analyse.py`, `seed_analyse.py`,
    `qscan_final.py`, and the driver `run_point_any.py`.
- **g-scan towards the classical line g → 0** (2026-12-03; h = 0.125,
  β = 0.01, L = 101, seed 42, 100 build steps; all tail checks ≤ 2.6e-16).
  - Plateau D at χ = 32, all n (n-independent to 3–4%):

    | \|g\| | 0.07 | 0.1 | 0.125 | 0.15 | 0.2 | 0.2625 | 0.3 | 0.35 |
    |---|---|---|---|---|---|---|---|---|
    | D | 0.0024 | 0.0074–0.0083 | 0.0171 | 0.030–0.031 | 0.111–0.116 | 0.409 | 1.01 | 3.5 (no plateau) |

  - χ check:
    - g = −0.1, n = 4: χ = 32/48/64 give 0.0083 / 0.0110 / 0.0112. So
      **χ = 32 is 25% low there** and χ ≥ 48 is converged.
    - g = −0.15 (n = 4): χ = 48 is +9% on χ = 32.
    - g = −0.2 (n = 2): χ = 48 is −4.5% on χ = 32.
    - Those last two are within the L = 101 seed spread, which is
      unmeasured at small g.
  - **No clean power law.** Using the highest χ at each g, the local slopes
    d ln D / d ln|g| are 2.8 (0.1 → 0.15), 3.9 (0.15 → 0.2) and 5.0
    (0.2 → 0.2625). The χ = 32 global fit of 3.88 ± 0.18 averages over this
    curvature; don't quote it as an exponent.
  - **Window caveat at small g.** D(t) is negative or oscillatory up to
    t ≈ 60–100 there, a transient lasting roughly the inverse effective
    hopping 1/(3.2 g²). The default window start t = 40 includes it.
    - g = −0.1, n = 1 (m = 500): 0.0074 over [40, 235] but 0.0082 over
      [100, 235], against 0.0085 for n = 4. The apparent 11% n-dependence
      was the transient.
    - Windows from t = 100 move every small-g point by 2–10%.
    - g = −0.07 may still be drifting down at t = 470 (0.0025 over
      [100, 470], 0.0023 over [235, 470]).
  - Theory notes (2026-12-03, not established):
    - **h⁻²:** at h = 0, J_E is exactly conserved (TFIM), and
      J̇_E = i h [Σ Z, J_E] = 2ghJ Σ(X_i Z_{i+1} − Z_i X_{i+1}) exactly.
      Golden rule / memory matrix then gives Γ_J = 4h² I_F, where I_F is
      the time integral of that operator's normalised infinite-T TFIM
      autocorrelation. So D ≈ g²J² / (2h²(J²+g²+h²) I_F), whose local
      slope is −2 − 2h²/(J²+g²+h²) (−2.21 at h = 0.125). Matching
      D = 0.39–0.43 needs I_F ≈ 2.2–2.4, which ED of the TFIM could test.
    - **g → 0:** single flips are off-resonant (ΔE ∈ ±2h, ±2(2J ± h)).
      - Larmor part: the off-resonant current oscillates at Ω ~ 2h and is
        dephased at rate γ ∝ g², so it gives D ∝ g²·γ/Ω² ∝ g⁴.
      - Resonant part: the second-order constrained exchange
        ↑↓ ↔ ↓↑ (when Z_{j−1} = Z_{j+2}, a folded-XXZ-type hop of amplitude
        ≈ 3.2 g²) gives D ∝ g², unless the effective model is
        integrable or fragmented.
      - Expected crossover: the local slope falls from ~4 towards 2 as
        g → 0. That fits the measured 5.0 / 3.9 / 2.8 trend, but
        |g|/2h = 0.3–1 is not perturbative.
  - Not done: seeds, and L = 201. The L = 101 caveat from the q-scan
    applies.
  - Scripts (scratchpad): `gscan_analyse.py`, `run_point_g.py`.
- **Low temperature** (provisional: one χ, 100 build steps). Γ/s2 =
  0.558 ± 0.014 at β = 0.5 and 1.023 ± 0.002 at β = 1.0 (clean plateau
  over t = 100–500). Not yet checked: 200 build steps, χ = 48, n = 2.
  - **β = 2 gives no D.** The build residual is 4.9e-8, 1.2e-8, 2.8e-9 at
    100, 200, 400 steps (second order), and |x|² still moves by ~0.3% per
    doubling. D_inst has no plateau at any step count and does not
    converge with steps. C_hh falls below 0.1 by t ≈ 350.
- **Lanczos ≡ the user's dense eigh route.**
  - Validated on noisy states to ~1e-13 in C_hh and D(t): at L = 32,
    χ = 8 with β = 0.05 and 2 (frozen regime), and at L = 10, χ = 28,
    β = 0.05 (relaxing regime, n = 1 and 2).
  - It is Gauss quadrature: m nodes are exact for moments up to degree
    2m − 1, so t_max ≈ 2m/R, where R is the Ritz half-range (≈ 4.3, giving
    ≈ 0.47m; measured 0.52m). It fails sharply past that point.
  - Gap picture (2026-12-05, χ = 80, L = 201, seed 7): the edge is
    t* ≈ 2π/δ₀, where δ₀ is the Ritz spacing at the band centre (not
    the mean spacing: nodes cluster at the band edges). With b_n → b_∞
    ≈ 1.83, the nodes are Chebyshev-like on [−2b_∞, 2b_∞], δ₀ ≈ 2πb_∞/m,
    so t* ≈ m/b_∞ ≈ 0.55m. Measured: 2π/δ₀ = 0.57m at m = 1000 and the
    1e-3 break at 0.55–0.58m for m = 100–1000. 2m/R (R = 4.12, the
    extremal Ritz value) = 0.49m is the conservative Bessel bound.
  - Running without reorthogonalisation (3 vectors in memory) is
    adequate: ghost Ritz values split their weight correctly.
- **Tangent C_JJ vs exact Kubo C_JJ** (2026-11-23; h scan at J = 0.25,
  g = -0.2625, β = 0.01, χ = 32, m = 500). The comparison is an exact
  infinite-T typicality calculation of the total energy current
  J_E = gJ Σ(Y_i Z_{i+1} − Z_i Y_{i+1}) on L = 14/16/18 rings, which are
  converged in L to t = 40.
  - C(0) = 2g²J²·L·(norm.) is independent of h, and the tangent result
    matches it.
  - The tangent C(t)/C(0) agrees with exact until t ≈ 3 and then deviates
    by 0.10 at h = 0.125 and 0.21–0.26 at h = 0.25–0.5.
  - At h = 0.125 the deviation is **χ-independent** (χ = 20–50 all give
    ~0.10 for t ≤ 10, with C(10) = 0.11 tangent against 0.22 exact). It is
    a projection systematic, not a convergence issue.
  - At h = 0.5 the exact C_JJ really is underdamped (Larmor precession at
    2√((h+J(z+z'))²+g²), dominant line 1.13). The tangent result
    oscillates longer than exact: amplitude ~0.25 against ~0.1 at
    t = 20–35.
- **Literature comparison** (2026-12-05; papers read from arXiv).
  - **Leviatan et al., arXiv:1702.08894, is exactly this Hamiltonian.**
    Their Eq. (1) is J S^xS^x + h_x S^x + h_z S^z with spin-1/2 S = σ/2
    and {J, h_x, h_z} = {1, 0.25, −0.525}. In Paulis that is 0.25 XX +
    0.125 X − 0.2625 Z, i.e. our (J, h, g) = (0.25, 0.125, −0.2625)
    after X ↔ Z. Same operator, so same time units.
    - Their Eq. (4) is E(x,t) = E_0/√(2πDt) exp[−x²/(2Dt)], variance Dt,
      so D_Leviatan = 2 D_ours (we use ∂_t e = D ∂²e, variance 2Dt).
    - Fig. 2(b) (read off the plot; no number in the text): D/J ≈ 0.52–
      0.56 for χ ≥ 12, i.e. **D ≈ 0.27 in our convention** (0.54 if
      their Eq. (4) convention was not what they fitted with).
      Fitted from the x = 0 amplitude only, real-time TDVP on ensembles of
      random MPS, L = 101, infinite T. Our 0.385 sits between the two
      readings and matches neither. Unresolved.
  - **DAOE, Rakovszky, von Keyserlingk, Pollmann, arXiv:2004.05177, is a
    different coupling point.** Eq. (4): Σ g_x X + g_z Z + ZZ (Paulis,
    unit ZZ per bond), g_x = 1.4, g_z = 0.9045, infinite T, d² = 2Dt
    (our convention). **D ≈ 1.40**, extrapolations agree to ≈ 1%. Not
    directly comparable to the Leviatan point, but runnable here as
    (J, h, g) = (0.25, 0.226125, 0.35) with D_DAOE = 4 D_ours (H scaled
    by 1/4 scales D by 1/4). That is the cleanest available benchmark.
  - **DAOE point run directly (2026-12-06)**: (J, h, g) = (1, 0.9045, 1.4),
    L = 201, χ = 48, β = 0.01, 200 build steps, n = 1, m = 600, seeds
    42/7/13/21; tail check bypassed at the user's request.
    - Ritz scales: b_∞ ≈ 9.4, central gap ≈ 0.098 → t* ≈ 64 (the 0.55m/b_∞
      rule holds). D(t) oscillates to t ≈ 30 (1.48, 0.49, 0.73, 0.49 at
      t = 5, 10, 20, 30), then 0.56, 0.53, 0.52 at t = 40, 50, 60.
    - **D = 0.534 ± 0.008** (fit [20, 60], sd over seeds; [30, 60] gives
      0.534, [15, 45] 0.553). **2.6× below DAOE's 1.40** in the same
      convention: not a factor of 2 or 4, so not a convention slip.
    - Caveats: s1–s4 moved 1–2% between 100 and 200 steps (build not
      converged); s5–s12 seed dependent, then a flat seed-independent
      plateau at 3.1e-14 (vs 1.5e-16 at the Leviatan point). χ
      convergence at these couplings untested; window only to t ≈ 64.
    - **Exact check (2026-12-06): the χ = 48, β = 0.01 full-coupling tangent run is wrong here, DAOE is
      right.** Infinite-T Green–Kubo, J_E = Σ i[h_j, h_j+1] (bond-centred
      h_j), periodic L = 14/16/18, t ≤ 25. Not a diagonalisation: sparse
      H and J_E in the full 2^L basis (no symmetries), Haar-random states
      evolved with scipy expm_multiply (dt = 0.05), trace by dynamical
      typicality (4/4/2 states; ~0.5% scatter in C(0); L = 18 plateau
      0.0066/0.0083 per sample, so ±15%). ~8 min per state at L = 18; script validated against the g = −0.35 ED
      (D(40) = 1.19 at L = 14 vs 1.17 recorded). Running D(t) at t = 10,
      20: 1.44/1.69, 1.40/1.55, 1.38/1.50 for L = 14/16/18. Late C_JJ has
      a finite-size plateau (0.020, 0.012, 0.007 of C(0)); subtracting the
      linear growth gives 1.27, 1.31, 1.35, rising toward DAOE's 1.40.
    - Exact C_JJ decays monotonically to a small positive tail. The
      tangent C_JJ agrees with ED only to t ≈ 1.2 (and D(t) to t ≈ 2.5,
      so normalisations match), then overshoots at t ≈ 2 and swings to
      −0.33 at t ≈ 6–12. That too-coherent backflow is what gives 0.53.
      Same under-dephasing pattern as h = 0 / h = 0.5, much stronger.
      Seeds identical, so systematic; χ dependence still untested.
      Figure: FIG_DIR/DAOE_ED_vs_tangent_..._m_600.png; ED script
      ed_daoe.py lived in the session scratchpad.
    - **Scaling check (2026-12-06): the failure is not the tangent method
      at this point.** Same couplings ÷ 4, (0.25, 0.226125, 0.35), β = 0.01,
      χ = 48, 200 steps, m = 300, seeds 42/7 (~56 min for 2). Equivalent to
      the full couplings at β = 0.0025 with time ×4. Tails on the floor
      (1.5e-16); s2, s3, s4 smaller by 4.0, 64, 255 (orders β, β³, β⁴).
      - 4·D′(4t) tracks the exact L = 18 D(t) to ≈ 0.02–0.07 for all
        t ≤ 30 (1.244 vs 1.214 at t = 5, 1.502–1.522 vs 1.500 at t = 20).
        Fit over full-units [15, 30]: 4D′ = 1.520 / 1.505. Exact ≈ 1.35–
        1.5, DAOE 1.40. C_JJ has no negative lobe.
      - Lanczos: 4b′_n/b_n = 0.995, 1.000, 0.996, 1.000 for n = 0–3, then
        0.86, 0.98, 1.17, 1.26, 0.6, 0.3 from n = 4. The full-coupling run
        goes wrong at b_4, i.e. D(t) already wrong by t ≈ 2.
      - So the full-coupling β = 0.01 run is a numerical/β artefact. Two
        candidates: (a) build step error, dτ‖H‖ 4× coarser (s1–s4 still
        moved 1–2% from 100 → 200 steps; 3.1e-14 tail plateau); (b) the
        tangent result depends on how many perturbative Schmidt orders sit
        above the rounding floor (s5 resolved in full run, not in quarter).
        Test: full couplings, β = 0.01, 800 steps (same dτ‖H‖ as quarter).
        (b) would mean the tangent D has a spurious β dependence, which
        matters for any dD/dβ scan.
      - Figure: FIG_DIR/DAOE_scale_check_full-vs-quarter-vs-exact_*.png.
    - **β sweep (2026-12-07): it is (b), a spurious β dependence.** One
      build at the quarter couplings, χ = 48, L = 201, Δβ = 5e-5/step to
      β = 0.1 (2000 steps, 5.4 h for 2 seeds), snapshots at β′ = 0.01,
      0.02, 0.03, 0.04, 0.06, 0.08, 0.1 under the user naming
      (steps = β/5e-5). β′ = 0.01 snapshot bit-identical to the original
      200-step state. m = 300, seeds 42/7; 4D′ fitted over full-units
      [15, 30]:
      - β′ = 0.01 / 0.02 / 0.03 / 0.04 / 0.06: 1.51, 1.25, 0.66, 0.64,
        0.73. β′ = 0.08, 0.1: D(t) has no plateau (3.1–3.4, 5.5 and
        rising). Physically D can change by ≲ (βε)² ≈ 2e-3 here.
      - β′ = 0.04 at fine steps gives 0.61/0.66 vs 0.534 at the coarse
        200-step full-coupling build: step size is a ~15% effect, not the
        cause.
      - b0–b3 move only 0.2–1.4% over the whole sweep; b4 jumps 16% between
        β′ = 0.01 and 0.02 and then stays. That coincides with s5 surfacing
        above the rounding floor (1.5e-16 → 1.8e-15 → 2.4e-14 → 1.3e-13 at
        β′ = 0.01–0.04). s_k scales as β^k-ish (s3, s4, s5 grow by 15.6,
        39, 104 from β′ = 0.04 → 0.1, i.e. 2.5^3,4,5), so these are
        physical Schmidt values. The blow-up at β′ ≥ 0.08 coincides with s6
        surfacing (1.3e-13 at 0.1).
      - Reading: the tangent dynamics changes qualitatively each time a
        new perturbative Schmidt order rises above floating-point
        resolution. The good runs (Leviatan β = 0.01, quarter DAOE β′ =
        0.01) are the ones with only s1–s4 resolved. dD/dβ from this method
        near infinite T is not trustworthy until this is understood.
      - Figure: FIG_DIR/beta_sweep_J_0.25_h_0.226125_g_0.35_L_201_D_48_dbeta_5e-5_m_300_seeds-42-7.png.
- **Truncate/re-pad test (2026-12-07): inconclusive on s5, but shows
      the tangent Lanczos is fragile to sub-1e-13 content.** β′ = 0.04
      state cut to rank R on every bond, re-padded to χ = 48 (zeros, or
      + 1e-15 noise), user's current_response_weights_lanczos, m = 300.
      - Rank-5 control (keeps s5) does NOT reproduce the original: 4D(t)
        swings −0.9 → 1.5 → −1.0 (fit 0.29) vs 0.61. So exact-zero padding
        is itself not neutral.
      - Rank 4, zero pad: D(t) grows without bound (fit 9.4); seeds 42 and
        7 identical (deterministic completion). Rank 4 + 1e-15 noise: also
        unbounded (4.7), and different again.
      - b0–b3 identical in every variant (1.005, 1.000, 1.004, 1.000 ×
        β′ = 0.01 values); b4/b4(0.01) = 1.162 original, 0.820 zero pad,
        1.162 noise pad, 1.162 rank 5. From b4 on, the coefficients
        depend on what sits in directions of Schmidt weight ≲ 1e-13.
      - Figure: FIG_DIR/trunc_test_beta0.04_rank4_*.png; script
        trunc_test.py in the session scratchpad.
- **Unpadded / pad-after test (2026-12-07): the zero-weight directions
      are what make D come out right — but only with the content the
      single-site χ = 48 build gives them.** Quarter DAOE, m = 300.
      - β′ = 0.01 is exactly rank 4 (centre spectrum 1, 1.3e-3, 1.3e-9,
        1.6e-12, then ≤ 1e-16). Cutting it to rank 4 at χ = 4 (discarding
        ~1e-16) turns fit 1.52 into unbounded growth (4D(t) 1.8, 3.7, 8.0,
        12.8 at t = 5, 10, 20, 30; fit 9.3). β′ = 0.04 rank 4 at χ = 4 is
        the same (9.5), and identical to rank-4 zero-padded to 48, so zero
        padding ≡ no padding. β′ = 0.04 rank 5 at χ = 5: wild (0.29), as
        the zero-padded control.
      - So the rank-r tangent space alone does not dephase the current;
        the directions attached to zero Schmidt values act as the decay
        channel. This supersedes the "arbitrary contamination" reading of
        the truncate/re-pad test.
      - Pad after with fresh noise does NOT reproduce: rank-4 β′ = 0.01
        padded to 48 with 1e-14·rand gives fit 4.8 (two noise seeds agree
        to 1%), b4/b4(ref) = 1.164, b5 = 1.252. Same for a genuinely
        unpadded build (two-site tdvp2_step from the χ = 1 product state,
        cutoff 1e-14, same dβ = 5e-5; reached rank 4, ~3 s/step; its s4 =
        7.8e-13 vs 1.6e-12 in the χ = 48 build) padded with 1e-14 noise:
        fit 4.7, same b ratios. Fresh noise gives a reproducible but
        wrong answer; the χ = 48 single-site build leaves *structured*
        content in the null directions (from H acting on the noise over
        the build), and that content is what gives 1.52 at β′ = 0.01 and
        0.61 at β′ = 0.04.
      - Anneal test (done): two-site unpadded build for 201 − E evolutions,
        pad to 48 with 1e-14·rand on bulk tensors (as inf_T_thermofield),
        then E single-site steps exactly as finite_T_thermofield, so all
        land on β′ = 0.01 (steps = 200). Fit 4D′: E = 0 → 4.8, E = 10 →
        0.81, E = 50 → 0.45 / 0.46 (two noise seeds), E = 150 → 0.66.
        Never approaches 1.52; non-monotone in E; seed-independent.
      - b4/b4(original β′ = 0.01) = 1.163 ± 0.001 in EVERY filled variant
        (all anneals, fresh-noise pads, and the original sweep states at
        β′ = 0.02, 0.03, 0.04, both seeds); 0.82 at rank 4 unpadded; 1.000
        only for the two original β′ = 0.01 builds (seeds 42, 7). So the
        original β′ = 0.01 run is the outlier, and its agreement with the
        exact D (1.52 vs ≈ 1.4–1.5) may be coincidental. The tangent-space
        D for a fixed physical state ranges 0.45–9 depending on content
        of zero-Schmidt-weight directions: the method is not well defined
        here without a rule fixing that content.
      - Suggested check (not run): exact infinite-T Lanczos coefficients
        b_n of the energy current (sparse, L = 16–18, small q) — which of
        b4 = 0.82 / 1.00 / 1.16 × ref, if any, is physical. Diagnostic
        number only, not for plots (user removed the recursion band).
      - Figure: FIG_DIR/unpadded_test_J_0.25_h_0.226125_g_0.35_L_201_m_300.png;
        scripts lanczos_variant.py, build_unpadded(_E).py, anneal.py in the scratchpad;
        build states in RUN_DIR/unpadded_build/.
- **L = 101, χ = 40 β′ sweep (2026-12-07)**, quarter DAOE, seed 42, one
      build at Δβ′ = 5e-5/step with snapshots every 50 steps, n = 1,
      m = 300; spectra in SPECTRUM_DIR (user naming; β = 0 is the raw
      inf_T state, saved as steps_0). 22 min wall-clock, ≤ 4 processes.
      The S = 200 snapshot is bit-identical to the get_state build.
      - Fit 4D′ [60, 120]: β′ = 0 → 2.96; 0.0025 → 1.59; 0.005 → 1.61;
        0.0075 → 1.70; 0.01 → 1.48; 0.0125 → 1.25. (L = 201 χ = 48:
        1.51–1.52 at 0.01.)
      - β = 0 (unevolved noise in the null directions) is 2× off; 50
        build steps already bring it to the finite-β cluster (b3 jumps
        0.686 → 0.711 at once). Among built states D wanders ±15%,
        non-monotonically, for a physical β dependence of O(β²) ~ 1e-4.
        b4: 0.773, 0.859, 0.857, 0.849, 0.873, 0.976 — the 0.0125 drop
        tracks a +12% b4 jump with s5 still at the floor (2e-16), so here
        it is not s5 surfacing.
      - Reading: the "any completion is as good as another" hypothesis
        fails for the raw-noise completion; for built completions it
        holds only to ~±15% on D at a single seed. Treat that as the
        systematic on single-seed L = 101 χ = 40 data.
      - Figure: FIG_DIR/beta_sweep_L101_D40_DAOEq_dbeta_5e-5_m_300.png;
        scripts build_beta101.py, beta101_sched.sh, beta101_analyse.py
        (scratchpad).
      - **Continued to β′ = 0.025** (restart from the saved S = 200 state;
        restart check at 0.0125: fidelity 1 − 7e-16, fit 1.260 vs 1.246
        uninterrupted, b4 within 0.6% — restarts are ~1%-neutral).
        Fit 4D′: 0.015 → 1.255, 0.0175 → 1.277, 0.02 → 1.272, 0.0225 →
        1.114, 0.025 → 0.875 (the last two have no plateau; D(t) peaks at
        t ≈ 5 and falls, C_JJ develops a negative lobe at t ≈ 6).
      - **b4 is piecewise constant**: 0.773 (β = 0) | 0.849–0.859
        (0.0025–0.0075) | 0.873 (0.01, transitional) | 0.976 (0.0125) |
        1.005–1.007 (0.015–0.025). D tracks it: ≈ 1.6–1.7 on the first
        plateau, 1.26 ± 0.01 on the second (0.0125–0.02, four points).
        b5–b7 drift down steadily from 0.015 on; s5 crosses above the
        floor at ≈ 0.02 (4.4e-16 at 0.015, 2.0e-15 at 0.02, 7.7e-15 at
        0.025), coinciding with the loss of the plateau.
      - Typicality reference (own scripts, not for plots): raw D(t)
        1.38–1.53, finite-size-subtracted 1.27/1.31/1.35 at L = 14/16/18.
        The second plateau (1.26) is closer to the subtracted values
        than 1.48 at β′ = 0.01 was.
      - Figures: FIG_DIR/beta_sweep_L101_D40_DAOEq_dbeta_5e-5_m_300_to_beta_0.03.png,
        FIG_DIR/beta_sweep_summary_L101_D40_DAOEq_m_300.png. Unused
        state at S = 550 (β′ = 0.0275) in RUN_DIR. Note: lanczos_variant.py
        hard-coded L = 201 until this run; its earlier (L = 201) uses
        are unaffected.
      - **q-scan on the second plateau** (n = 1–4, q = 0.062–0.249, states
        at β′ = 0.015/0.0175/0.02 reused; 9 Lanczos runs, ~20 min, 3
        processes). Fit 4D′ [60, 120]:
        - β′ = 0.015: 1.255, 1.232, 1.247, 1.106 (n = 1–4)
        - β′ = 0.0175: 1.277, 1.262, 1.275, 1.124
        - β′ = 0.02: 1.272, 1.223, 1.145, 1.003
        n = 1–3 at 0.015/0.0175 are q-independent: 1.258 ± 0.017 (sd, 6
        values). n = 4 drops ~12% and its D(t) has no plateau (peak at
        t ≈ 5, then a slow fall) — the same signature as the β′ ≥ 0.0225
        breakdown. At β′ = 0.02 the drop starts already at n = 3, so 0.02
        is the edge of the plateau. C_hh(t′ = 120)/C0 ≈ 0.12 at n = 4, so
        the fit window is not the issue.
      - Figure: FIG_DIR/qscan_plateau2_L101_D40_DAOEq_m_300.png; script
        qscan101_analyse.py (scratchpad). Spectra in SPECTRUM_DIR.
      - **L = 201 confirms the second plateau** (existing χ = 48 sweep
        states, Δβ′ = 5e-5). β′ = 0.01 sits on the first plateau (b4 =
        0.857/0.860, D = 1.520/1.505), β′ = 0.02 on the second (b4 =
        0.997 both seeds, D = 1.262/1.230), β′ = 0.03 is past s5
        surfacing (D 0.63/0.69).
      - **q → 0 at L = 201, β′ = 0.02** (n = 2, 3 added; 4 runs, 1300 s
        each in parallel). Fit 4D′: seed 42: 1.262, 1.247, 1.225; seed 7:
        1.230, 1.219, 1.200 (q = 0.031, 0.063, 0.094). Within a seed, D
        falls monotonically with q, with the same slope for both seeds
        (the seed offset is constant across q, as at the Leviatan point).
        Paired fit, common slope: linear in |q| gives a = −0.54 ± 0.05,
        D0 = 1.278 / 1.250 (seed-mean 1.264); in q² gives D0 = 1.264 /
        1.236 (1.250). **D0 ≈ 1.26 ± 0.02** (seed spread ± form choice).
        D(t) at L = 201 still drifts down slowly over t = 15–30 (~1–3%).
      - At equal q = 0.063, L = 101 (1.255/1.277) sits 2–4% above L = 201
        (1.247/1.219), as found at the Leviatan point, so don't pool the
        two sizes in one q fit (the pooled fit gives a flat slope, 1.24).
      - Figure: FIG_DIR/qscan_plateau2_L201_L101_DAOEq_m_300.png; script
        qscan201_analyse.py (scratchpad).
- **Reverse imaginary-time test (2026-12-08, cloud session) — feasibility
      test only (L = 51)**, quarter DAOE, L = 51, χ = 24, seed 42, noise 1e-14, n = 1, m = 300. Built to
      β′ = 0.01 with finite_T_thermofield(0.01, steps=200), then back with
      finite_T_thermofield(−0.01, steps=200): 201 evolutions each way, so
      the reversal exactly undoes the forward build. 14 min each way here;
      Lanczos took ~65 min per state only because 3 processes oversubscribed
      BLAS threads; with OMP_NUM_THREADS set, m = 300 takes ~35 s here.
      - Reversed state = exact inf-T TFD to 1e-16 (fidelity with the
        noiseless χ = 1 TFD); the forward state had 1.5e-4 infidelity. Centre
        Schmidt tail: raw 2.7e-14, 1e-14, 1e-14, then ~1e-28; reversed all
        filled at the ~1e-15 rounding floor (1.2e-15 … 3e-16).
      - Fit 4D′ [60, 120]: raw 2.54 (no plateau, rises 1.27 → 2.75 over
        t′ = 15–120), forward 0.58 (peak ~1.6 at t′ ≈ 20, then 0.47–0.6),
        **reversed 0.86, flat from t′ ≈ 15** (0.96, 0.92, 0.90, 0.87 at
        t′ = 15, 30, 60, 120); C_JJ almost free of ringing.
      - b0–b4 for raw and forward agree to 0.1%, but **reversed b2 is 8.5%
        lower** (0.646 vs 0.705) and b4 is 3% higher: null-direction content
        reaches lower order than in the earlier tests (b4 upward only).
      - Caveat: L = 51 / χ = 24 is not a good reference. The forward state
        gives 0.58, where L = 101 χ = 40 gives 1.48, and the exact value is
        ≈ 1.27–1.35, so the reversed 0.86 is still ~35% low. Single seed. Next:
        repeat at L = 101 χ = 40, where raw and forward spectra already exist.
      - Spectra in SPECTRUM_DIR: L_51_D_24 beta_0/steps_0 (raw), beta_0.01/
        steps_200 (forward), and the same name with "_reversed" (attr
        "reversed" describes it). Figure:
        FIG_DIR/reverse_test_L51_D24_DAOEq_beta_0.01_m_300.png. Scripts
        (build/spec/diag/analyse.py) stayed in the session scratchpad.
- **β′ → 0 extrapolation figure (2026-12-08)**: 4D′ fits for the L = 101
      χ = 40 and L = 201 χ = 48 sweeps, with D0 + aβ′² fitted over
      0 < β′ ≤ 0.02. Both give 4D′₀ ≈ 1.60, but a quadratic is the wrong
      model across the two plateaus (≈1.6 and 1.26), so the intercept just
      tracks the first plateau. Plotting check, not a result.
      FIG_DIR/beta_sweep_extrap_L101_L201_DAOEq_m_300.png.
- **Round trips at L = 101 (2026-12-14 to 16, cloud session)**, quarter
      DAOE, χ = 40, seeds 42 and 7, noise 1e-14, n = 1, m = 300. One forward
      build per seed with snapshot S taken after S + 1 evolutions (β′ =
      S·5e-5, the sweep convention), then S + 1 evolutions of the opposite
      step back to β′ = 0. Depths β′ = 0.005, 0.01, 0.02 … 0.08 and −0.005,
      −0.01 (negative β′: the same build with the step sign flipped).
      - **Exact inf-T b0–b8 at L = 101** (MPS Lanczos of the tangent
        response from the χ = 1 TFD, compressed to χ′ = 48, discarded weight
        ≤ 8e-23): 0.01588, 0.45276, 0.70136, 0.71088, 1.00783, 1.28209,
        1.56836, 1.69769, 1.92046. File in SPECTRUM_DIR:
        ..._L_101_n_1_exact_infT_lanczos_b0-8.h5.
      - Fit 4D′ [60, 120], seeds 42 / 7 (raw seeds 3.04 / 3.54):

        | β′ | round trip | forward |
        |---|---|---|
        | −0.01 | 1.32 / 1.29 | 1.51 / 1.58 |
        | −0.005 | 1.48 / 1.53 | 1.69 / 1.76 |
        | 0.005 | 1.51 / 1.63 | 1.74 / 1.82 |
        | 0.01 | 1.33 / 1.41 | 1.54 / 1.54 |
        | 0.02 | 1.00 / 0.96 | 1.15 / 1.15 |
        | 0.03 | 0.55 / 0.52 | 0.64 / 0.71 |
        | 0.04 | 0.76 / 0.72 | 0.61 / 0.68 |
        | 0.05 | 0.74 / 0.76 | 0.63 / 0.72 |
        | 0.06 | 0.74 / 0.74 | 0.80 / 0.91 |
        | 0.07 | 0.78 / 0.75 | 1.68 / 1.87 |
        | 0.08 | 0.72 / 0.78 | 4.0 / 3.85 |

      - **Round trips equilibrate fast but to an uncontrolled value.**
        D(t′) is flat (2–6%) from t′ ≈ 20–30 at every depth. The plateau
        falls with depth to 0.03, then **saturates at 4D′ ≈ 0.75 ± 0.03 for
        β′ = 0.04–0.08**, both seeds, with a fixed low-order signature (b2
        −6%, b3 −2%, b4 +10–18%) for 0.04–0.07; at 0.08 b2 −9%, b3 +15%.
        So the return leg forgets the path once it is long enough, but
        lands on a fixed point that is not the exact inf-T tangent space.
        b5+ stay scattered (30–120%), seed spread 10–30%.
      - **Depth, not sign, sets the round-trip error**: ±0.005 and ±0.01
        give matching fits and b_n signatures (b4 ≈ +0.9 at ±0.01).
      - **Forward snapshots**: b0–b3 exact at every β′; b4 13–16% low on
        the first plateau (β′ ≤ 0.01) and exact (0.2%) from 0.02, matching
        the second plateau; b5+ 13–23% low. Seed spread 0.2–0.4%. b0
        shifts odd in β′ (±0.1%). From 0.06 the fit rises (1.8 at 0.07, ~4
        at 0.08, no plateau) with almost no change in b0–b8, so a nine-
        coefficient check misses it.
      - **Cross-machine systematic**: same seed and code as the user's
        machine, but b_n differ from b4 (built states) or b1 (raw), giving
        4–10% in D (seed 42, 4D′ here / repo: raw 3.04 / 2.96, β′ 0.005
        1.74 / 1.61, 0.01 1.54 / 1.48, 0.02 1.15 / 1.27). Thread count 1
        vs 2 was bit-identical. So the null-direction content is machine
        dependent; forward spectra from this run carry "_cloud".
      - Spectra in SPECTRUM_DIR, L_101_D_40, seeds 42 and 7: raw
        (beta_0/steps_0) and forward snapshots with "_cloud", returned
        states with "_roundtrip" (attrs "state" and "source" describe each).
        Figure: FIG_DIR/roundtrip_L101_D40_DAOEq_beta_-0.01_to_0.08_m_300.png.
        Costs (OMP_NUM_THREADS=1, 4 processes): 2.2 s per evolution,
        ~195 s per m = 300 spectrum. Scripts stayed in the scratchpad.
      - **Noiseless round trip (2026-12-16)**: same build from
        inf_T_thermofield(101, 40, noise=0), to β′ = 0.01 and back. Two
        simultaneous runs were bit-identical (states and b_n), so it is
        deterministic on one machine; the zero-block completion is still
        LAPACK's choice, so cross-machine agreement is untested. Much worse
        than noise 1e-14:
        - raw: **b0 +412%** (noisy: exact), 4D′ fit 0.16, D(t′) swings
          −2 … 6;
        - forward: b2 −29% (noisy exact to b3), 4D′ 1.64, oscillating;
        - round trip: b0 −2.6%, b2 +15%, b3 +73%, 4D′ 4.1, rising with no
          plateau.
        The noise is what makes the completion generic, and a generic
        completion is what gets b0–b3 right; the round trip does not
        repair a structured one. Cause of the raw b0 error not traced
        (exact-zero Schmidt values in canonical_states are the first
        suspect). Spectra: L_101_D_40 ..._noise_0_seed_none_..., "_cloud"
        (raw, forward) and "_roundtrip". Figure:
        FIG_DIR/noiseless_roundtrip_L101_D40_DAOEq_beta_0.01_m_300.png.
- **χ scan at L = 201 (2026-12-16/17, cloud session)**, quarter DAOE,
      χ = 32, 48, 64, 80, seeds 7/13/21/42, noise 1e-14, n = 1, m = 300.
      One build per (χ, seed) at Δβ′ = 5e-5, snapshots S = 200/300/400
      (β′ = 0.01/0.015/0.02, sweep convention). Fit 4D′ [60, 120], mean
      ± sem over 4 seeds:

      | β′ | χ = 32 | χ = 48 | χ = 64 | χ = 80 |
      |---|---|---|---|---|
      | 0.01 | 1.59 ± 0.04 | 1.523 ± 0.006 | 1.490 ± 0.010 | 1.511 ± 0.010 |
      | 0.015 | 1.18 ± 0.02 | 1.227 ± 0.007 | 1.245 ± 0.006 | 1.252 ± 0.011 |
      | 0.02 | 1.16 ± 0.03 | 1.268 ± 0.011 | 1.236 ± 0.010 | 1.211 ± 0.017 |

      - χ = 32 is not converged (seed sd 3–6× larger, offsets 0.06–0.1).
      - β′ = 0.01: converged at ≈ 1.50 ± 0.02 from χ = 48, non-monotone.
      - β′ = 0.015 rises 1.227 → 1.245 → 1.252, with shrinking steps.
      - β′ = 0.02 falls 1.268 → 1.236 → 1.211: −0.057 from χ = 48 to 80,
        about 2.8σ. A small residual χ drift, possibly not finished.
      - **The two plateaus survive χ.** b4 ≈ 0.86 (0.843–0.871) at
        β′ = 0.01 for every χ and seed; 0.995–0.997 at 0.015 and 0.02.
        b0–b3 identical across χ, seeds and machines. So which plateau a
        state lands on is set by build depth, not truncation. At χ = 80
        the second plateau is 1.21–1.25, just below the exact/typicality
        1.27–1.40.
      - Plateaus flat over [60, 120]: peak-to-peak 0.013–0.029 at χ = 80.
        Some D(t′) curves turn over sharply after t′ ≈ 130, outside the
        window.
      - Cross-machine, χ = 48 seeds 7/42 against the user's spectra:
        0.7–1.6% in 4D′, tighter than the 4–10% seen at L = 101.
      - Spectra in SPECTRUM_DIR under the plain user naming (L_201,
        D_32/48/64/80, steps_200/300/400). The four that would overwrite
        the user's own (χ = 48, seeds 42/7, β′ = 0.01/0.02) carry
        "_cloud". Figure:
        FIG_DIR/chi_scan_L201_D32-80_DAOEq_beta_0.01-0.02_m_300.png.
      - Costs (OMP_NUM_THREADS=1, 4 processes), s per evolution: χ = 32
        3.5, 48 7.3, 64 12.4, 80 22.5. m = 300 spectrum: ~38 min at
        χ = 80, ~20 at 64. Whole scan ~9 h wall clock. Snapshot states
        (up to ~200 MB each at χ = 80) were not kept in the repo.
- **Operator-string tangent spaces (2026-12-20, cloud session)**, the
      user's idea of choosing the padding directions up front instead of
      building them. Quarter DAOE, L = 101, exact inf-T TFD (no β-build),
      n = 1, m = 300, or m = 500 where t* = m/b∞ was too short. Fit 4D′
      over [60, 120].
      - **Construction.** At β = 0, O|TFD⟩ = vec(O)/√2 is a product state,
        so no TDVP is needed: the bond states can be written down.
        - Left states at bond p: all Pauli strings on the last
          min(ℓ, p+1, L−1−p) sites. Right states mirror this.
        - The rest of χ is filled with random orthonormal states (the
          "bath").
        - The result is exact isometries contracting to the TFD. They were
          injected by replacing `tangent.canonical_states` inside a
          scratchpad driver, with no repo edit.
        - Check at L = 6, brute force: with χ = 4^ℓ, T is exactly
          span{non-identity Pauli strings of length ≤ 2ℓ+1}, dimension
          207 at ℓ = 1 and 1791 at ℓ = 2. The user's Lanczos matches dense
          Lanczos of P H_asym P to 2e-13.
        - So this is a hard, DAOE-like length cutoff without DAOE's
          damping.
      - Results, 4D′ (bath = χ − 4^ℓ random states):

        | strings kept | bath | 4D′ | b_n vs exact |
        |---|---|---|---|
        | none (ℓ = 0) | 15 / 63 | 9–45, no plateau | b0 +1234% |
        | length ≤ 3 | 0 / 12 / 60 / 124 | ballistic / 2.22–2.37 / 1.97 / 1.96 | b0–b3 exact, b4 −15…−28% |
        | length ≤ 5 | 0 / 48 / 112 | ballistic / 1.82 / 1.74 | b0–b7 exact, b8 −0.3% |
        | length ≤ 7 | 0 / 16 / 64 | ballistic / 1.94 (rising) / 1.67 | b0–b8 exact (≤1e-12) |

        - "Exact" means agreement to ≤ 1e-10 with the exact inf-T b0–b8
          file.
        - Seed spread is 0.2–0.4% for bath ≥ 48 and 6% at bath 12.
        - At length ≤ 7 with bath 64, D(t′) still creeps up 2% across the
          window (1.657 → 1.691).
        - m = 300 and m = 500 agree to 1e-3 in C up to t′ ≈ 100 (ℓ = 3)
          and t′ ≈ 123 (χ = 128, ℓ = 2).
      - **Strings alone are ballistic.** A finite q-sector (48, 768 and
        12288 strings for lengths ≤ 3, 5, 7) under a Hermitian projection
        has a discrete spectrum and so a Drude weight. A cutoff without
        damping cannot dissipate. The decay has to come from a
        near-continuum of extra directions.
      - **A bath without strings is catastrophic.** The two-site terms of
        h_q are not in T, so P h_q is not conserved (b0 off by 12×). Bond
        states must at least contain the strings h is made of. This
        probably also explains the noiseless raw b0 +412% (untested).
      - **Strings plus a bath are deterministic but biased high.** 4D′
        goes 1.96 → 1.74 → 1.67 with string length, against DAOE 1.40 and
        the β′-built plateaus 1.48 and 1.26.
        - The bath size matters as much as the strings. At ℓ = 1 the bath
          has saturated by 60 states, at ℓ = 2 it has not by 112, and at
          ℓ = 3, bath 16 vs 64 gives 1.94 vs 1.67.
        - **Exact low-order b_n do not fix D.** The ℓ = 3 runs get all of
          b0–b8 exact and give 1.67. The β′ = 0.015–0.02 built states get
          only b0–b4 right (b5+ 13–23% low) and give 1.26.
        - b∞ grows with ℓ: 2.2–2.3, 2.6 and 3.35 at ℓ = 1, 2, 3
          (χ = 64–128). So longer strings need larger m: t* ≈ 90 at
          m = 300 for ℓ = 3.
      - Cost wall: χ ≥ 4^ℓ before any bath. At L = 101 (OMP_NUM_THREADS=1,
        4 processes) a Lanczos step takes 0.10, 2.0, 3.5 and 11.7 s at
        χ = 16, 64, 80, 128. ℓ = 4 (χ ≥ 256 plus a bath) would be
        ~1 day per spectrum.
      - Spectra (npz, not in the user's naming) and the figure
        `strings_L101.png` are in the session scratchpad, along with the
        scripts `string_mps.py`, `validate_small.py`, `run_string.py`
        and `fig_strings.py`.
      - **String bath (2026-12-21)**: the bath filled with *long Pauli
        strings* in place of random states. At each bond, keep all window
        strings and draw the extra χ − 4^ℓ states uniformly from the
        discarded one-site extensions of the previous bond's kept strings.
        Bath strings then form lineages that grow by one site per bond
        (median length at the middle bond: 13 at χ = 64 ℓ = 1, 5 at ℓ = 2,
        9–12 at χ = 128 ℓ = 2, 5 at χ = 128 ℓ = 3). The tangent space is
        then *only* strings: all strings of length ≤ 2ℓ+1 plus a random
        subset of long ones (L = 6 brute force: dimension = predicted
        string count, 1791 / 4095; user's Lanczos = dense to 2e-13).
        m = 500, seeds 42 and 7, so t* = m/b∞ ≥ 149.

        | χ, length ≤ | random bath 4D′ | string bath 4D′ | string-bath 4D(t′) at 20 / 40 / 60 / 90 / 120 |
        |---|---|---|---|
        | 64, 3 | 1.97 | −0.32 / 0.00 | 1.16–1.29, 0.75–1.02, 0.23–0.41, ≈ −0.2, −0.3 |
        | 64, 5 | 1.82 | 0.75 / 0.81 | 1.26, 1.39, 1.21, 0.77, 0.39 |
        | 128, 5 | 1.74 | 0.75 / 0.78 | 1.27, 1.36, 1.17, 0.76, 0.44 |
        | 128, 7 | 1.67 | 1.36 / 1.32 | 1.23, 1.42, 1.45, 1.34, 1.17 |

        - **No plateau anywhere.** D(t′) peaks (≈ 1.3 at length ≤ 3,
          ≈ 1.4 at length 5, ≈ 1.45 at length 7, at t′ ≈ 20, 35 and 55)
          and then falls. C_JJ develops a persistent negative lobe:
          coherent backflow, the same signature as the β′ ≥ 0.0225
          breakdown and the full-coupling DAOE failure. The fit values
          above are not D estimates. Only the trend is meaningful.
        - b0–b7 are exact for ℓ ≥ 2 (b8 −0.3%), as with the random bath.
          The low-order b_n can't tell the two apart. The b_n tails are
          spikier with the string bath (panel c).
        - At ℓ = 2, χ = 64 and 128 agree to ~3%, so adding more
          string-bath states doesn't help. The peak moves later and higher
          as the exactly kept window grows.
        - Reading: a space spanned only by Pauli strings has
          sparse, graph-like H_asym couplings (string → string), with
          dead ends where lineages stop. It reflects weight back coherently
          instead of absorbing it. The random bath works because each of its
          states is a dense superposition over many strings, which looks
          like a continuum. So the decay channel needs to be *generic*,
          not merely large or long-ranged. This fits the earlier finding
          that structured completions (noiseless, zero pad) fail.
        - Scripts (scratchpad): `string_bath_mps.py`, `validate_bath.py`,
          `run_bath.py`, `bath_analyse.py`, `fig_bath.py`. Figure
          `string_bath_L101.png`. Cost: 2.0 s/step at χ = 64 and 12.2 s/step
          at χ = 128 (4 processes).
  - **Exact check at the Leviatan point (2026-12-06)**, same method
    (sparse expm_multiply + typicality, infinite T), L = 14/16/18 with
    8/6/3 states, t ≤ 60. Per-state sd of D(t) ≈ 1% (L = 16/18).
    - Raw D(60) = 0.473/0.461/0.456; late C_JJ plateau 2.3/1.9/1.5% of
      C(0), falling with L, so the raw rise is finite size.
    - Linear-growth subtraction over [30, 60] / [40, 60]: 0.399/0.406,
      0.399/0.407, **0.407/0.414 (L = 18)**. Exact D ≈ 0.41 ± 0.01.
    - **Tangent (χ = 64) 0.387 is ≈ 6% low** (4–9% over windows/L).
      Agrees to t ≈ 6, then C_JJ decays *faster* than exact over
      t ≈ 6–20 (no negative lobe here). So "under-dephasing" is the
      wrong label in general: in both checks the tangent C_JJ falls
      below exact, giving D too low; at DAOE via spurious negative
      backflow (2.6×), here via faster decay (6%).
    - Figure: FIG_DIR/Leviatan_exact_vs_tangent_..._m_600.png.
  - Kloss, Bar Lev, Reichman, arXiv:1710.09378 does not study this model
    (XX/XXZ/ladder only). Relevant warning: apparent χ convergence of
    TDVP hydrodynamics does not guarantee accuracy (ladder: D ≈ 0.2 at
    late times against exact 0.95).
- **Recursion-method D (2026-11-23): NOT REPRODUCIBLE, do not use.** Code
  and b_n were lost with the scratchpad; the user has no such code.
  "Exact" overstated it: b_1–b_35 exact, the tail linearly extrapolated.
  Removed from all figures 2026-12-05. Original note kept for the record:
  - Method: exact operator Lanczos of J_E under [H, ·] at infinite T, in
    the Pauli-string basis of the infinite translation-invariant chain;
    b_1 … b_35 exact. The b_n were then extended linearly, and
    D = 2g²J²/(J²+h²+g²) · ∫c dt.
  - Result: **D = 0.430 ± 0.005**. The spread comes from using 20–35
    exact b_n and fitting the last 6 or 10. The c(t) matches L = 18 ED to
    0.015 for t ≤ 40.
  - The user's tangent D_estimate (χ = 32, seed 42, β = 0.01) gives 0.41,
    5% low. The five-seed 0.43 ± 0.03 agrees. The raw running integral of
    the tangent C_JJ gives only 0.385, so the C_hh-ratio estimator is the
    better one.
  - The tangent C_JJ(t) shape is wrong (it dips at t ≈ 13 and bumps at
    t ≈ 19). The integral comes out roughly right anyway.
- **Tangent b_n vs exact b_n** (same couplings). The first three agree to
  0.2%. They deviate from n = 4 (0.68 against 0.88), where a_n also
  becomes nonzero (exact a_n = 0). Beyond that the tangent b_n saturate at
  ~1.6 while the exact b_n keep growing (4.0 at n = 35). The saturation
  value sets the Ritz range ≈ ±2b_∞.
- **Integrable limit h = 0** (L = 101, χ = 32/48, two seeds, m = 1000,
  checked against exact free fermions with the same h_q).
  - |x|² and C(0) agree to 2e-5. C_JJ(q,t) agrees to ≤ 0.01 up to t ≈ 100.
  - After that the tangent shows a coherent oscillation (C_JJ = +0.73 at
    t = 500) where the exact result dephases (+0.05).
  - The result is independent of χ, seed and m. There is no spurious
    damping: the method does not turn ballistic transport into diffusion.
- **Exact diagonalisation limits (15.5 GB machine).** Peak memory is about
  4 × one dense matrix (H_tan, eigh's copy, the eigenvectors, workspace),
  so dim ≲ 12–14k. At χ = 28 that means L ≈ 10 (dim 12,207: H_tan 141 s,
  eigh 1,592 s as a single process). At L = 10 the decay is too fast
  (Γ⁻¹ ≈ 5) to be hydrodynamic, so ED can validate the numerics but cannot
  measure D.
- **Costs** (4 processes in parallel unless stated; memory ≲ 300 MB per
  Lanczos process):

  | run | tangent dim | β-build, 100 steps | Lanczos per step |
  |---|---|---|---|
  | L = 101, χ = 20 | 116k | ~190 s | 0.37 s |
  | L = 101, χ = 28 | 226k | ~320 s | 0.62 s |
  | L = 101, χ = 32 | 295k | ~375–395 s | 0.87–0.91 s |
  | L = 101, χ = 48 | 660k | ~690 s | 2.26 s |
  | L = 201, χ = 16 | 152k | ~350 s | 0.65 s |
  | L = 201, χ = 32 | 602k | ~770 s | 1.4–1.56 s |
  | L = 10, χ = 28 | 12k | ~27 s | 0.05 s |

  Build time scales linearly with the step count. Six-way parallel
  oversubscribes the machine (χ = 32: 2.45 s/step against 0.87) and is
  slower in total than batches of four. Use at most four processes.

## Pick up here (2026-11-24)

The scratchpad below can be cleared at any time. If it has been, the
scripts need rebuilding from the descriptions in "Things established".

`C:\Users\charl\AppData\Local\Temp\claude\a65ed1ede35427b3\3ac3a207-bd20-4c8b-9989-e5c83f3f58f1\scratchpad`

1. **Finish the h-scan recursion check** (started 2026-11-24 ~00:48).
   - Exact b_1…b_34 for h = 0.25, 0.375, 0.5 are in
     `recursion_h{h}.npz`. Each passed the sum rule.
   - `analyze_recursion_h.py {h}` was running. Its output goes to
     `analysis_h{h}.log` and `idea2_h{h}.png`. If those are missing or
     empty, rerun it, one h at a time.
   - To read from it:
     - recursion D (plateau over t ≈ 40–150, before the chain-end upturn)
       and its spread over fit choices (n_exact, fit window,
       even/odd-parity fit, N = 4000 vs 8000);
     - the user's D_estimate from the saved h-scan runs (0.087, 0.012,
       0.003);
     - the first n where tangent b_n departs from exact (it was n = 4 at
       h = 0.125);
     - recursion c(t) against ED (L = 16/18) for t ≤ 40.
   - Watch for even/odd staggering in the exact b_n at large h (magnetisation
     is nearly conserved). If the parity-fit and plain-fit D disagree, the
     extrapolation is unreliable there; say so rather than quote a number.
2. **g-scan checks: DONE 2026-11-25.** Results:
   - **Recursion method fails at g = −0.35 and −0.1.** The exact
     b_1…b_34 are irregular (increments jump by ±0.3 at g = −0.1), so the
     linear extrapolation is arbitrary. D(t) changes sign and depends on
     the fit choice even at t = 20. With b_34 ≈ 3–4.5, 34 coefficients fix
     c(t) only to t ≈ 8–12. It works only when b_n is smooth and c decays
     fast, as at the Leviatan point.
   - **g = −0.35, exact ED.** L = 16 and L = 18 agree to 0.003 up to
     t = 40. c(t) decays slowly: 0.51, 0.31, 0.20, 0.14 at t = 10–40,
     τ ≈ 29 late on. The running D is 1.17 at t = 40 and still rising. An
     exponential tail gives D ≈ 1.5, a rough lower-bound-ish estimate.
     The tangent running integral is 1.39 at t = 40 (19% high): it decays
     too slowly.
   - **g = −0.35, q check.** n = 1 against n = 2 at L = 101 (χ = 32,
     seed 42). n = 1's D_estimate rises with no plateau (2.9 at t = 100,
     4.5 at t = 200). n = 2's C_hh overshoots negative and its D_estimate
     diverges. C_hh collapses neither in q·t nor in s2·t, so this is the
     ballistic–diffusive crossover. Dq²τ ≈ 0.17 at n = 1 and 0.7 at n = 2,
     so it is **not hydrodynamic at L = 101**. It needs L ≳ 200 (n = 1)
     for Dq²τ ≲ 0.05.
   - **g = −0.1, ED at L = 16 only.** C_JJ oscillates strongly (Larmor),
     and the running D swings between 0.02 and 0.09, unresolved by t = 40.
     The tangent deviates from exact by up to 0.42 for t ≤ 40. Its b_2 is
     already 4.5% off. No D is available from either exact method.
   - **Pattern across h = 0 and h = 0.5:** the tangent projection
     under-dephases, giving too much coherence. At the Leviatan point the
     error is small (D 5% low). g = −0.35 was first listed here too, but
     the L = 201 run (below) shows that was a finite-q effect.
   - **L = 201, n = 1 at g = −0.35: DONE 2026-11-25** (χ = 32, seed 42,
     m = 1000, β = 0.01). It took 2678 s as a single process: build
     730 s, Lanczos 1.95 s/step. Dq²τ ≈ 0.04, so this is hydrodynamic.
     - C_hh is a pure exponential down to 0.47 at t = 500. D_estimate
       plateaus at 1.55–1.67 over t = 60–500. The fitted Γ/s2 is 1.60,
       1.66, 1.64 and 1.60 over [50,150], [100,250], [150,300] and
       [100,500]. **D ≈ 1.6** (one seed; expect ~±10% seed spread).
     - Exact: ED to t = 40 plus an exponential tail gives ≈ 1.5 (rough).
       They agree to ~7%, within the tail's uncertainty.
     - Correction to the "19% high" note above: that was mostly a
       finite-q effect at L = 101. At L = 201 the tangent C_JJ matches L
       = 18 ED to 0.057 for t ≤ 40, and the running integral at t = 40 is
       1.23 against an exact 1.17 (5% high). The q → 0 C_JJ shows no
       sign of under-dephasing here.
     - The g = −0.35 misbehaviour in the user's g-scan figure was
       therefore **L = 101 being too short** (qℓ not small), not a method
       failure. Rule of thumb: check Dq²τ ≲ 0.05 before trusting a
       plateau, and use τ from the C_JJ decay.
   Original plan, kept for reference: The g scan at h = 0.125,
   from g = −0.35 to −0.1, misbehaves away from −0.2625.
   - At g = −0.35, D(t) rises with no plateau and C_JJ goes negative at
     t ≈ 70, like the h = 0 ballistic wave. The suspicion is qℓ ~ 1:
     not hydrodynamic at L = 101, n = 1.
   - At small |g|, D is small and oscillatory. That is likely physical,
     the same off-resonant precession as at large h.
   - To do:
     - (a) the recursion method at g = −0.35 and g = −0.1 (`recursion.py`
       hardcodes g = −0.2625 in `__main__`, so make it an argument). This
       gives the q → 0 D directly.
     - (b) a q-dependence check with the user's code at g = −0.35: n = 2
       at L = 101 (reuses the cached state, ~8 min), and n = 1 at L = 201
       (~40 min). A Γ/s2 that depends on q means the regime is not
       hydrodynamic.
   - Run (a) only after step 1 has finished, so the machine isn't
     oversubscribed.

## Open (as of 2026-10-25)

- β = 1 checks: 200 build steps, χ = 48, n = 2.
- β = 0.0015 test of the s4-floor explanation.
- q-scaling and the β ≤ 0.1 points redone at noise 1e-14 with more seeds
  (the β = 0.01 and 0.1 points used 1e-10 and two seeds each).
- Times beyond t = 500 (m ≈ 2000).
- Whether the generic completion is the physically right one.
- Comparison with Leviatan's infinite-temperature D.
