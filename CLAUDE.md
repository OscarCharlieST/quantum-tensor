# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rules for working in this repo

- **Don't add or edit Python files (`.py`) in the repo without asking first.** The user wants to keep
  understanding their own code. New code goes in the session scratchpad by default; propose moving it
  into the repo and wait for a yes.
- Updating this CLAUDE.md is fine whenever it's warranted.
- **Cloud sessions commit and push to the `mobile` branch**, which logs all cloud work. Use it instead of
  a session-generated `claude/...` branch; that name can't be created anyway, because a branch named
  `claude` exists on the remote.
- Generating data and figures through the repo's own functions is fine, e.g. spectra written to
  `lyapunov/relaxation/spectra/` and figures to `lyapunov/relaxation/figures/` by `response_me.py`.
- Cloud sessions (Linux container, `quantum-tensor` environment): the system Python has the deps.
  `python3 path/to/script.py` can't import `qtensor`, because the script's folder goes on `sys.path`
  instead of the repo root. From the repo root, use `python3 -m pkg.module`, or prefix
  `PYTHONPATH=.`. numpy is 2.x there, so `updatemethod.exact_method` (`np.product`) fails; the Lanczos
  path is unaffected.

## What this is

A personal research toolkit for simulating 1D quantum spin chains with matrix product states (MPS),
built for finite-system TDVP (Time-Dependent Variational Principle) time evolution. The current physics
focus (visible in the notebooks and `qtensor/thermofield.py`) is: building finite-temperature states via
thermofield/purification doubling, evolving them (symmetric vs. antisymmetric evolution of the auxiliary
copy), and studying energy transport (e.g. fitting energy-density profiles to a diffusion equation) in a
tilted transverse-field Ising chain.

This is not a packaged library — there is no `setup.py`/`pyproject.toml`, no `__init__.py` in `qtensor/`,
no dependency manifest, and no test runner or linter configured. Code is developed and run interactively
from Jupyter notebooks at the repo root, which import `qtensor.*` relying on the notebook's cwd (repo
root) being on `sys.path`. Treat this as a research script collection, not a distributable package —
don't introduce packaging scaffolding unless asked.

## Design choice: no external tensor-network library

All MPS/MPO logic is hand-written on top of **numpy** and **scipy** (`scipy.linalg` for SVD/`expm`/`eig`,
`scipy.optimize.curve_fit` for post-processing fits). The only tensor-contraction helper used is
[`ncon`](https://github.com/mhauru/ncon) (numbered-leg `einsum`-style contraction) — it is not a
tensor-network framework, just a contraction convenience function; there is no automatic gauge tracking,
no built-in truncation, no graph/network abstraction. `quimb` and `tenpy` appear only in
`quimbtest.ipynb` / `tenpy_test.ipynb` as external references/comparisons — they are not used by
`qtensor` itself and shouldn't be treated as dependencies of the package.

Only the Anaconda base env (`C:\Users\charl\anaconda3\python.exe`) has the dependencies; bare `python`
in the shell is the Store stub. CuPy was tried for the Lyapunov work and removed: float64 on a consumer
GPU runs at 1/64 of float32, measured 1.1x versus the CPU. If it is ever revisited, note that CuPy 14
requires numpy >= 2, which this repo cannot take (`np.product` in `updatemethod.exact`).

Other runtime dependencies actually imported by `qtensor`: `h5py` (state checkpointing), `progressbar`
(sweep progress bar in `tdvp`), `matplotlib` (`qtensor/visualise.py`, `qtensor/thermofield.py`), and
`numba` (`jit`/`njit`/`numba.typed.List` are imported in `finiteTDVP.py` and `updatemethod.py` but not
currently applied to any function — dead/planned-only import, not active acceleration).

## Running things

There's no build/lint/test command. In practice:
- Work happens in the top-level `.ipynb` notebooks (`active.ipynb`, `normal_tdvp.ipynb`,
  `commutator_trace.ipynb`, `matexptest.ipynb`), run from the repo root so `import qtensor...` resolves.
  These are working/scratch notebooks for dynamically exercising features, not documentation — don't
  invest effort maintaining or explaining their contents beyond what's needed for a specific task.
- `qtensor/tests.py` is **not** a pytest suite — it's a handful of manual sanity-check helpers
  (`verify_norm`, `verify_lcan`, `verify_rcan`, `verify_expectation`) meant to be called ad hoc from a
  notebook on the object you just built, not run automatically. Note `verify_expectation` calls a
  `mpo_expect` that doesn't exist anywhere in `qtensor/operators.py` (likely stale after a rename to
  `expect`) — a pre-existing bug, not something to silently "fix" as a side effect of an unrelated task.
- Saved simulation states live under `states/*.h5`, written/read via `mps.save()` /
  `states.load_mps()`, named by convention like `L_{sites}_D_{bond_dim}_{tag}.h5`.

## Core data model

Two thin dict-backed container classes carry all the state; the actual math lives in module-level
functions in `states.py` / `operators.py` that operate directly on raw numpy arrays (or on `mps`/`mpo`
objects via `[]` indexing) rather than being methods on the class:

- **`states.mps`** (`qtensor/states.py`): wraps `{site_index: tensor}` where each tensor is rank-3
  `(d, D_left, D_right)`. Carries gauge bookkeeping as plain mutable attributes rather than as part of the
  type — `form` (`'none'|'left'|'right'|'center'`), `c_site` (current orthogonality centre),
  `centred`/`bond_centred`/`normalized` flags. Nothing enforces these are kept consistent; simulation code
  (`finiteTDVP.py`) trusts them via `assert state.form == ...` rather than deriving gauge from the data.
- **`operators.mpo`** (`qtensor/operators.py`): wraps `{site_index: tensor}` where each tensor is rank-4
  `(d, d', D_left, D_right)`, plus boundary vectors `l`/`r` to contract at the chain ends. Supports algebra
  as operators: `+`/`-` (direct sum of bond dimension — not compressed), `@` and `.combine()` (sequential
  composition/product of MPOs), `.trace()`.
- Both classes are keyed by arbitrary sorted integer site labels (not required to be `0..N-1`), so
  `sorted(self.sites)` is the recurring idiom for iterating the chain in order.

**Shared index convention** (repeated as an ASCII diagram at the top of `states.py`, `operators.py`, and
`finiteTDVP.py` — keep it in sync if leg ordering ever changes): MPS tensor legs are `(physical, left,
right)`; MPO tensor legs are `(physical_ket, physical_bra, left, right)`; `ncon` calls throughout the
codebase are written against this exact ordering, so changing it in one place requires updating the
matching numbered-leg lists everywhere else — there's no type system enforcing it.

## How the pieces call into each other

`qtensor/simulation/finiteTDVP.py` is the orchestration layer:

1. `tdvp(state, operator, t_f, steps, method=...)` is the entry point. It right-canonicalizes the state,
   builds initial left/right environment dictionaries (`L_con`/`R_con`, keyed by site — cached and updated
   incrementally rather than recontracted from scratch each step, so each local update stays roughly
   `O(D^3)` instead of `O(N D^3)`), then alternates `tdvp_sweep_r` / `tdvp_sweep_l` per time step.
2. Each sweep (`tdvp_sweep_r`/`l`) walks the chain calling `tdvp_step_r`/`l` per site, which: evolves the
   current centre tensor forward by `dt/2` via the pluggable `method`, re-orthogonalizes it with
   `states.left_orthogonal_tensor`/`right_orthogonal_tensor` (this is also where SVD truncation to
   `max_bond_dim` happens), evolves the resulting bond tensor *backward* by `dt/2` (the standard two-site
   TDVP splitting), and folds it into the neighboring tensor before advancing `state.c_site`.
3. The `method` argument is a `updatemethod.TDVPMethod(c_method, b_method)` — a pluggable pair of
   functions for evolving a centre tensor and a bond tensor under `exp(-i H_eff dt)`. This is the
   performance-critical, swappable layer:
   - `exact_method()`: builds the full effective Hamiltonian explicitly and calls dense
     `scipy.linalg.expm` on a `(d·D_l·D_r)²`-sized matrix — correct at any bond dimension but scales
     as roughly the cube of that size; fine for small/debug runs only.
   - `lanczos_method(epsilon, max_iters)` (the default): builds a small Krylov subspace by repeatedly
     applying the effective Hamiltonian (`apply_Heff_parts`/`apply_Heff_bond`) instead of forming it
     densely, then `expm`s only the resulting small (`max_iters`-dimensional) matrix. This is the intended
     way to reach large bond dimension — the docstring in `updatemethod.py` quotes ~4000x speedup at
     d=4, D=32, max_iters=16 vs. exact diagonalization, at the cost of `~(dt·|H|)^(max_iters+1)` error.
   - `ops.contract_left`/`contract_right` are the environment-update primitives shared by both the main
     sweep and the Lanczos environment contractions.
4. `qtensor/operators.py` supplies the Hamiltonians/observables as MPOs (`tilted_ising`, `total_z`,
   `single_site_pauli`, etc.) and the two expectation-value routines: `expect` (full-chain, assumes
   operator spans every site) and `local_expect` (centralizes the state at the operator's support first,
   for operators covering only part of the chain).
5. `qtensor/thermofield.py` builds on top of both `states.py`/`operators.py` and reuses
   `simulation.finiteTDVP.tdvp` unchanged: it doubles the physical dimension (`d -> d²`) to represent a
   purification of a mixed/thermal state, builds thermofield-doubled Hamiltonians
   (`thermofield_hamiltonian`, `symmetric_thermofield` — note there are two near-duplicate
   `thermofield_hamiltonian` implementations, one in `operators.py` and one in `thermofield.py`), and
   drives *imaginary*-time evolution (`dt -> -i·dt`) toward finite temperature
   (`finite_T_thermofield`, `near_thermal`, `near_thermal_delta_function`). `single_copy_expectation`
   computes expectation values against only the "real" copy of a purification (as opposed to the
   symmetric `local_expect`), needed when the auxiliary/disentangling copy isn't evolved symmetrically.
6. `qtensor/visualise.py` is a pure consumer of the `(state_history, expectations)` dicts returned by
   `tdvp(..., history=True, operators=[...])` — `state_history` is `{time: mps}`, `expectations` is
   `{time: [values]}`. This is the standard interchange format between simulation and plotting code.
   Also contains the Gaussian-fit / diffusion-constant-estimation helpers
   (`fit_gaussian(s)`, `estimate_D`, `estimate_diffusion_constant_from_widths`) used to analyze energy
   transport from `plot_energy_density_evolution` output.
7. `qtensor/simulation/tangentTDVP.py` currently exists but is **empty** — a stub for a planned
   tangent-space TDVP variant that hasn't been written yet.

## Research subprojects (`lyapunov/`)

`lyapunov/` is a *consumer* of `qtensor`, not part of it — self-contained research code that imports
`qtensor.*` the same way the notebooks do (run from repo root). Don't move its helpers into `qtensor`
without being asked. `lyapunov/WORKFLOW.md` is the practical record (pipeline, results, open items);
the per-folder READMEs carry the physics arguments.

Two subprojects, split because the original question had two different answers:
- `lyapunov/relaxation/` (active) — projects the antisymmetric thermofield Hamiltonian onto the MPS
  tangent space at the uniform-temperature thermofield double and diagonalizes it exactly, to get
  dephasing relaxation rates of local observables. `tangent_hamiltonian.py` builds the tangent basis
  (null-space tensors `V_L^n`) and the projected Hamiltonian, reusing `updatemethod.apply_Heff_parts`
  and `operators.contract_left/right` for every matrix element; `response.py` turns the spectrum into
  a response function and a relaxation time; `run_relaxation_scan.py` drives an L scan (~70 s).
- `lyapunov/tdvp_lyapunov/` (active) — full Lyapunov spectrum of single-site TDVP under the
  *symmetric* thermofield Hamiltonian, by Benettin QR with a Ginelli backward pass for covariant
  vectors, hunting hydrodynamic Lyapunov modes. Tangent vectors are real coordinates in the
  orthonormal `V_L` frame of a *single* canonicalization pass per point (`frame.py`); only
  Hilbert-space overlaps ever cross between points, which is what makes the gauge drift
  harmless. The one-step tangent map is the exact generator `−i(H_tan X + conj(K X))`
  (`tangent_generator.py`), where `K` is the second fundamental form contracted with `(1−P)Hψ`, with
  polar-factor transport between frames and the exponential applied to the vectors rather than formed
  (`expm_action`, 38x faster than `scipy.expm` at 2n ≈ 4000). A finite-difference route served as the
  independent cross-check and was removed on 2026-09-17 once it agreed. `hlm.py` builds
  local-temperature template modes and measures where their weight sits in the spectrum — the
  hydrodynamic-mode diagnostic. Drivers: `run_lyapunov.py` (spectrum) and `run_template.py`
  (`k = 1` — seed the tangent flow with one local-temperature template and watch it; minutes rather
  than hours, because the cost is the generator and transport, which don't depend on `k`). Runs since
  2026-09-17 take `k = 2n` — both halves of the spectrum — so the `±λ` pairing residual is measured,
  not assumed, and serves as a health check. **New runs default to β = 0.1** (2026-09-17):
  hydrodynamics is a high-temperature expectation, and the temperature scan found β = 0.1 better
  conditioned than β = 1 and already saturated. The README's results table is the 2026-09-21 L and D
  scan at β = 0.1, `k = 2n` and `SEED_NOISE = 0`; β = 1 numbers survive only in the template,
  temperature and dispersion sections, labelled so. `lyapunov/relaxation/` keeps `BETA = 1.0`.
  Big h5 files go to `C:\Users\charl\lyapunov_runs` (outside OneDrive). The subproject README has
  results and next steps.

  **One-cut study (`cut_*.py`, 2026-09-25): the opposite limit.** With `max_bond_dim = N − m`, where
  N = d^(L/2) is the full centre bond, only the centre bond is truncated. The manifold is then exactly
  the rank-r matrix manifold of ψ reshaped across that cut, so the projector, its derivative and the
  generator have closed forms in one SVD. They are gauge-free and need no frames. At L = 8
  (N = 256), Route B's dense `n×n` generator (n ≈ 65k) is impossible, but a 256×256 matrix per
  tangent vector is cheap.
  - `cut_matrix.py`: the matrix picture.
  - `cut_rates.py`: trajectory-only rate bounds `±ν_a/s_i`, plus the exact H_sym evolution via the
    physical H.
  - `cut_benettin.py`: Route B's step in ambient coordinates. It reproduces Route B's per-block
    `log R_ii` to 4e-14 at L = 4.

  Two traps met along the way:
  - Every matrix fed to the stacked GEMMs must be contiguous: a strided slice silently drops numpy
    off BLAS, costing about 40x.
  - Integrating the full ambient flow with frozen G and projecting afterwards is second order but
    loses volume, so it was replaced with the tangent generator plus polar transport.

  The rates here are large (λ_max ≈ 2.7 at L = 6), so **dt = 0.05 is too coarse at L = 8**: it
  gives a 17% low bias on the top-8 sum. Use dt = 0.0125, as measured by `validate_cut_dt.py`.

Key result worth not re-deriving: `H_asym` is exactly Hermitian and annihilates the thermofield double
exactly, so the tangent-space projection has a real spectrum and **all Lyapunov exponents at that fixed
point are exactly zero**. Nonzero exponents require linearizing along a trajectory where `Hψ ≠ 0`, where
the tangent-projector-derivative term survives — which is why the project split.

## Research subproject (`langevin/`)

Also a *consumer* of `qtensor`, same rules as `lyapunov/`. Single-site TDVP of the noisy, rearranged
TDVP Langevin equation of arXiv:2111.06408 (reference MATLAB: github.com/AndrewHallam/Langevin), with
the user's notes on the Ito/Stratonovich inconsistency in `langevin/ito_issues.tex`. Each step is
`finiteTDVP.tdvp_step` under the MPO `H + sum_m c_m F_m` (real `c`, so Hermitian; `models.with_onsite_fields`),
with `c = S(gamma A + dW/dt)`. Schemes `paper` / `euler` / `heun` differ only in how `c` is chosen
(`heun` = Stratonovich predictor-corrector). `langevin/README.md` has the results and the
reference-code issues found.

Key result worth not re-deriving: for single-site bath operators, `P F_j psi = F_j psi` exactly
(a one-site unitary keeps the bond dimension), so `A_m = i<[H, F_m]>` and `K_mn = i<[F_m, F_n]>`
are exact Heisenberg expectation values at any D, and `K` is exactly block diagonal. `brackets.py`
keeps the general projector route as the cross-check (`validate_brackets.py`).

Runs start from an *unpadded* product state and grow bond dimension with the new
`qtensor/simulation/twositeTDVP.tdvp2_step` until bonds reach `min(D, full)`, then switch to
single-site. Starting single-site TDVP from a zero-padded product state is gauge dependent:
measured mid-bond S(t=0.2) correct at D = 8, 16, 24, 48 but 7% low at D = 32 (L = 12).

## Lanczos fix (2026-09-16)

`updatemethod.lanczos_loop`/`lanczos_loop_bond` used single-pass Gram–Schmidt, which lost orthogonality
geometrically and produced a garbage vector once the Krylov space was exhausted — i.e. whenever a local
space had dimension ≤ `max_iters` (every bond tensor, and edge centres, at D = 4 with the default 16).
Local updates were off by ~1e-1. Now fixed with a second orthogonalization pass and
`max_iters = min(max_iters, dim)`; local updates match `expm` to 1e-16. **Results from Lanczos TDVP at
D ≤ 4 produced before this fix are suspect**, including in the notebooks.

## TODOs

- MPO tensors are frequently allocated as `np.complex64` (e.g. in `tilted_ising`, `symmetric_thermofield`)
  while MPS tensors and most `ncon` contractions default to numpy's `complex128` — this mixed precision
  is scattered through `operators.py`/`thermofield.py` and doesn't look deliberate; be aware it can
  silently upcast/downcast if you're chasing a precision or performance issue.
- `states.centralize_state`/`mps.centralize()` still silently discard the state's norm when normalizing
  the new centre tensor (the same issue `left_orthogonal_state`/`right_orthogonal_state`/`mps.apply()` had
  until it was fixed to return that norm) — not yet fixed, since `centralize` isn't on the `apply()` path.
- `lyapunov/relaxation/tangent_hamiltonian.py`'s `build_null_space_tensor` (the isometry-completion/null-space
  helper for a single MPS tensor) is a generically useful primitive that arguably belongs in `states.py`
  alongside `left_orthogonal_tensor`/`right_orthogonal_tensor`, not scoped to the Lyapunov project — left
  where it is for now to keep that subproject self-contained; revisit if another use for it turns up.
- **Canonicalization gauge is not reproducible across independent sweeps.** Wherever the Schmidt spectrum
  has near-degenerate or near-zero values (thermofield states routinely have them at 1e-11), the SVD's
  singular vectors are numerically arbitrary, so re-canonicalizing a state a second time lands in a
  *different* gauge. Anything that combines tensors from two separate canonicalization passes — centre
  tensors, environments, overlaps — must derive them from one shared pass (e.g. via bond matrices), not
  recompute them. This produces plausible-looking but meaningless numbers when violated; see
  `lyapunov/WORKFLOW.md` for the instance that caught it.
- **A padded rank-1 seed does fill its bond dimension under TDVP** — despite single-site TDVP being a
  fixed-rank manifold method, and contrary to what this file said until 2026-09-18.
  `thermofield.inf_T_thermofield` returns a rank-1 state zero-padded to bond dimension D, but
  `states.left_orthogonal_tensor` calls `la.svd(..., full_matrices=False)` and keeps every singular
  value including the exact zeros, so after one canonicalization the `A` tensors are dense isometries
  whose columns past the rank are an arbitrary orthonormal completion. The environments then have
  support on every bond index, `H_eff` couples the centre tensor into the zero-weight directions, and
  the evolution walks off the rank-deficient boundary into the interior. **Prefer `noise=0`**: measured
  at L=16, D=12, the noiseless build reaches full rank 12/12 with `||P H_asym psi*|| = 1.1e-7` against
  7.1e-2 for `noise=1e-2`, so the seed that was thought necessary was in fact the dominant error term.
  Note also that `tdvp` never truncates (no `max_bond_dim` is threaded through it), so bond dimension is
  fixed by whatever the initial state carries.
- `thermofield.th_onesite` passes `[site, W]` to `ops.mpo`, where every other caller passes a list of
  `(site, tensor)` pairs — it would raise on the `W[0]`/`W[1]` unpacking in `mpo.__init__`. Looks like a
  latent bug in a function nothing currently calls.
- Several `active.ipynb` cells call `thermofield.near_thermal(H, profile, D, steps=..., initial_state=...)`,
  which doesn't match the current signature `near_thermal(H, profile, initial_state, steps=100)` and would
  raise a duplicate-argument `TypeError`. The notebook cells are stale against a since-changed API — don't
  treat them as a guide to current usage (they are still a good guide to the *parameter regimes* used).
