# ChiralSE3-DFF: Chirality-Preserving $SE(3)$-Equivariant Vector-Scalar Denoising Force Fields

Official reference implementation and reproducibility suite for:

> **Chirality-Preserving $SE(3)$-Equivariant Vector-Scalar Denoising Force Fields for Coarse-Grained Molecular Dynamics**
> Hengyan Tian, Lina Dong, Fei Yang, Dengbang Jiang\*, Chunyin Li\*, and Minglong Yuan\*
> *Green Preparation Technology of Biobased Materials National & Local Joint Engineering Research Center, Yunnan Minzu University, Kunming, China*

Built upon the Denoising Force Field (DFF) framework of Arts et al. (*J. Chem. Theory Comput.* 2023, 19, 6151–6159; [`microsoft/two-for-one-diffusion`](https://github.com/microsoft/two-for-one-diffusion)), `ChiralSE3-DFF` replaces frame-dependent pairwise displacement embeddings with an exact $SE(3)$-invariant conservative energy head driven by attention-weighted polar and axial $SO(3)$ vector transport, all-time parity-odd scalar triple products, and time-gated confining/asymptotic energy potentials.

---

## Core Architectural Features

1. **Exact $SE(3)$ Invariance & Zero Rigid Torque:** Pairwise distances ($C^\infty$ regularized via $\sqrt{r^2 + \varepsilon} - \sqrt{\varepsilon}$), Gaussian RBFs, signed sequence separation, and FP64 center-of-mass subtraction ensure exact rotational equivariance and zero net force/torque (improving 1,000-rotation $SO(3)$ RSE from `4.16e-2` to `6.05e-5` on alanine dipeptide and from `2.23e-1` to `3.67e-5` on chignolin, with inference torque reduced to `1.3e-7`–`2.2e-7`).
2. **All-$t$ Parity-Odd Chirality ($O(3) \setminus SO(3)$):** Regularized signed dihedral triple products weighted by a soft floor ($w_{\mathrm{tors}}(t) \ge 0.20$) together with axial cross-product transport ($\mathbf{v}_j \times \hat{\mathbf{r}}_{ij}$) prevent mirror-image enantiomer collapse across every diffusion noise level.
3. **Time-Gated Stability Priors:** Smoothly gated short-range distance bowl ($V_{\mathrm{bowl}}$) and analytic high-noise Gaussian quadratic optimum ($V_{\mathrm{quad}}$) eliminate Langevin trajectory explosions (`0/500` exploded across all seeds, widths `nf=32..256`, and data scales `10K–500K`).
4. **Cross-Scale Extension (`multiscale=True`):** Parameter-matched 48-channel dual-resolution RBF bank ($24$ fine $\sigma=0.06$ + $24$ coarse $\sigma=0.28$) plus Layer-2 $SO(3)$ vector transport when `n_layers >= 3`.

---

## Repository Structure

```text
ChiralSE3-DFF/
├── models/
│   ├── chiral_se3_gt.py          # ChiralSE3GraphTransformer (standard, MS, ablations)
│   └── ddpm.py                   # Cosine-schedule GaussianDiffusion wrapper
├── dynamics/
│   ├── langevin.py               # Score-derived CG Langevin integrator
│   └── langevin_cgnet.py
├── scripts/
│   └── run_benchmark.py          # CLI parameter audit, ablations, & speed profiler
├── tests/
│   └── test_symmetry_and_physics.py  # Pytest suite (SO(3), parity, FD, C^2, torque)
├── results/                      # Raw IEEE 754 FP32 JSON ledgers from all Stage 1-2 exps
├── utils.py
├── requirements.txt
└── LICENSE
```

---

## Installation & Quick Verification

```bash
pip install -r requirements.txt
pytest -v tests/test_symmetry_and_physics.py
python scripts/run_benchmark.py --list_params --profile
```

Verified local verification output (IEEE 754 FP32):

```text
tests/test_symmetry_and_physics.py::test_parameter_counts[5-96-2-False-521400] PASSED [ 14%]
tests/test_symmetry_and_physics.py::test_parameter_counts[10-64-3-False-551928] PASSED [ 28%]
tests/test_symmetry_and_physics.py::test_parameter_counts[10-64-3-True-556293] PASSED [ 42%]
tests/test_symmetry_and_physics.py::test_so3_equivariance_translation_and_torque[False] PASSED [ 57%]
tests/test_symmetry_and_physics.py::test_so3_equivariance_translation_and_torque[True] PASSED [ 71%]
tests/test_symmetry_and_physics.py::test_all_t_chirality_and_o3_ablation PASSED [ 85%]
tests/test_symmetry_and_physics.py::test_conservative_fd_and_c2_hessian PASSED [100%]
============================== 7 passed in 2.92s ===============================
Ala2 ChiralSE3-DFF (N=5, L=2, nf=96)            : 521,400 params
Ala2 ChiralSE3-DFF (N=5, L=2, nf=64)            : 369,976 params
Ala2 w/o Layer-2 Attn (N=5, L=2, nf=96)         : 265,400 params
Chignolin ChiralSE3-DFF (N=10, L=3, nf=64)      : 551,928 params
Chignolin ChiralSE3-DFF-MS (N=10, L=3, nf=64)   : 556,293 params
Chignolin ChiralSE3-DFF (N=10, L=3, nf=128)     : 1,048,760 params
Protein G ChiralSE3-DFF (N=56, L=3, nf=96)      : 792,088 params
Profile on cuda (bs=128, N=5): 22.66 train steps/s
```

---

## Summary of Benchmark Results (IEEE 754 FP32, RTX 5080)

- **Alanine Dipeptide 4-Fold CV (`120K` steps, `521,400` params):**
  - Wins **4/4 folds** on both IID (`0.006091 ± 0.000212` vs `0.006510 ± 0.000327` baseline, paired *p* = `0.0247`) and Langevin simulation (`0.007973 ± 0.002276` vs `0.011153 ± 0.004488`, `0/2000` exploded), matching `400K–1M`-step official checkpoints (`0.007909`) with **3.3×–8.3× fewer gradient steps**.
  - At `240K` steps on Fold 1, reaches `Sim_JS = 0.006029` (`FE_MSE = 0.1032`) vs 1M-step official Fold 1 (`0.005790`, `0.1031`).
  - Reduces 1D $\phi$-PMF RMSE by **5.5×** (`0.186` vs `1.021 kcal/mol`) and saves **19.5%–28.3% peak VRAM** across $N = 5\dots 56$ beads.
- **Data-Limited & Multi-Seed Regimes (`50K` 3-seed / `10K–200K` scaling):**
  - `0/500` exploded across all seeds (`42, 43, 44`), capacities (`nf = 32..256`), and training sizes (`10K–500K`), whereas baselines experience `40%–100%` trajectory divergence at small widths/budgets.
- **CHARMM22\* Chignolin Cross-System Transfer (`N=10, L=3, 60K` steps):**
  - Eliminates the baseline's `17.4%–22.3%` rotational error down to `3.67e-5–1.03e-4` and achieves matching equilibrium IID sampling (`TICA_JS = 0.0142–0.0155`, `contact_corr = 0.9989`), while revealing a short-budget (`60K`) C$\alpha$–C$\alpha$ Langevin bond-stiffness trade-off (`1.3%–8.0%` breaks without classical bonded priors).

All raw JSON experiment ledgers are archived under [`results/`](./results/).

---

## Citation

```bibtex
@article{tian2026chiralse3dff,
  title   = {Chirality-Preserving {SE}(3)-Equivariant Vector-Scalar Denoising Force Fields for Coarse-Grained Molecular Dynamics},
  author  = {Tian, Hengyan and Dong, Lina and Yang, Fei and Jiang, Dengbang and Li, Chunyin and Yuan, Minglong},
  journal = {Journal of Chemical Theory and Computation},
  year    = {2026},
  note    = {Submitted}
}
```
