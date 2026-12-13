# Auditing ranking stability and minimum annotation disclosure in two-annotator image segmentation benchmarks

Code, archived numerical outputs, and verification scripts accompanying the manuscript *Auditing ranking stability and minimum annotation disclosure in two-annotator image segmentation benchmarks*.

Under shared per-image reference masks and fixed annotator quotas, disclosing a subset of alternative annotations can certify the minimum check count $K$ required to protect a model ranking while still leaving the minimality of the disclosure size $J$ unidentifiable. In the six-image pixel counterexample below, $K=3$ remains constant across every attainable saving on the hidden row, yet $J$ drops from 4 to 3 uniquely at the interior value $r_5=6$:

![Six-image counterexample showing constant K=3 and nonmonotonic J](reference/fig1-toy.png)

## Quick verification

Requires Python 3.11+ (with assertions enabled, i.e., without `-O`). The first three scripts use only the Python standard library:

```sh
python -B scripts/verify_results.py
python -B scripts/demo.py
python -B scripts/check_setting33.py
```

For exhaustive finite-domain enumeration and figure regeneration, install the dependencies in `requirements.txt`:

```sh
python -m pip install -r requirements.txt
python -B scripts/finite_domains.py
python -B scripts/figures.py --out plots
```

| Script | Requirements | Reproduces |
| --- | --- | --- |
| `scripts/verify_results.py` | Standard library | SHA-256 checks for all 45 archived result files in `results/index.json`, main Tables 1–2, Online Resource 1 Tables S1–S8, expert geometry pass rates, fixed-certificate confirmation audit, and runtime statistics |
| `scripts/demo.py` | Standard library | Six-image pixel counterexample (Fig. 1, Sec. 2.3): $K=3$ throughout, $J=3$ uniquely at $r_5=6$ |
| `scripts/check_setting33.py` | Standard library | Worked fundus example in Fig. 2(c) and Sec. 5.2 ($K=151$, original $J=157$, compatible release size 156) |
| `scripts/finite_domains.py` | NumPy | Exact brute-force enumeration of the $4\times 5$ and $5\times 6$ grids (Sec. 5.6 / Online Resource 1 Table S6: 49,008 comparable states, 9,769 local misses) |
| `scripts/figures.py` | NumPy, Matplotlib | Vector PDFs and 450 dpi PNGs for Figs. 1, 3, and Online Resource 1 Fig. S1 (saved as `fig4-runtime`) |

## Building the C17 batched sweep kernel

To compile the C17 sweep and cached direct kernels (`sweep.c`, `swap.c`, `cached.c`) and verify agreement across all triples on the six-image example:

```sh
python -B scripts/demo.py --build --cc cc
```

On Windows with Zig installed, pass `--cc "zig cc"`. The script builds `build/cache/sweep.dll` and checks exact agreement between the batched sweep and the cached direct baseline.

## Optional full replay from local data archives

Source fundus/dermoscopic images, individual expert masks, model checkpoints, and derived per-record count packets are excluded from this repository to respect upstream dataset licenses; see [DATA.md](DATA.md) for dataset sources and reconstruction steps. Given a local archive directory `ARCHIVE` containing the `seg-audit*` data folders, the following scripts replay all numerical sweeps, exact rational witnesses, spatial contours, fixed-certificate confirmation audits, and real-expert geometry checks:

```sh
python -B scripts/demo.py --packet ARCHIVE/seg-audit-v3/packets/confirm/joint/33.npz
python -B scripts/replay_packets.py ARCHIVE
python -B scripts/replay_witnesses.py ARCHIVE
python -B scripts/audit_fixed_confirm.py ARCHIVE/seg-audit-v3/packets/confirm/fixed
python -B scripts/check_expert_geometry.py ARCHIVE/seg-audit-v3/data/confirm_y.npy
python -B scripts/extract_case.py ARCHIVE/seg-audit-v3 contours.npz
python -B scripts/figures.py --out plots --contours contours.npz
```

## Mapping manuscript results to `results/`

| Manuscript item | Primary files in `results/` |
| --- | --- |
| Table 1 & Fig. 2 (Chákṣu confirmation, Secs. 5.1–5.2) | `v3_confirm_cases.csv`, `v4_final_candidate_cases.csv`, `v3_confirm_spatial_summary.csv`, `reference/setting33.json` |
| Table 2 (cross-dataset breakdown, Sec. 5.3) | `v2_local_decisions.csv`, `v4_final_candidate_cases.csv` |
| Common-loss ablation & discrete lattice proofs (Sec. 5.3; Online Resource 1 Table S5) | `v4_full_inventory.json`, `v4_ablation_cases.csv`, `v4_ablation_summary.csv`, `v4_full_witness_check.csv`, `v4_lattice_proof.json` |
| Geometric screen & sensitivity (Sec. 5.4; Online Resource 1 Tables S2–S3) | `v3_external_sensitivity.csv`, `v3_external_model_sensitivity.csv`, `v3_geometry_limits.json`, `chaksu_expert_geometry.json` |
| Policy trade-offs & fixed audit (Sec. 5.5, Fig. 3; Online Resource 1 Table S4) | `v4_full_policy_pairs.csv`, `v2_paired_selection.csv`, `chaksu_fixed_audit.json` |
| Finite pixel grids (Sec. 5.6, Fig. 1; Online Resource 1 Table S6) | `v4_pixel_full.json`, `v4_pixel4x5_full.json`, `v4_full_exhaustive.json` |
| Runtime benchmarks (Sec. 5.6; Online Resource 1 Table S7 & Fig. S1) | `v4_timing_paired.csv`, `v4_timing_rounds.csv`, `v4_timing_summary.csv` |

## Code organization and conventions

- **Core implementations** under `original/`:
  - Joint eight-cell pixel geometry and packet verification: `seg-audit/tests/public_geometry.py`
  - Organizer fixed/joint optimization: `seg-audit-v3/src/organize3.py`
  - External auditor, dual-price batched sweep, and pixel realization: `seg-audit-v2/src/{outside.py,sweep.py,sweep.c,swap.c,realize.py}` and `seg-audit-v3/src/external3.py`
  - RIGA geometric calibration and contour screening: `seg-audit-v3/src/{calibration.py,shape.py,single_geometry.py}`
  - Cached direct baseline, ablation, integer witness reconstruction, finite-domain enumeration, and timing: `seg-audit-v4/src/{cached.c,bench4.py,aggregate4.py,policy4.py,witness4.py}` and `seg-audit-v4/tests/{witness_check.py,pixel_universe.py}`
- **Indexing & packet layout**: Archived image, task, and row indices are zero-based (the six-image example in Sec. 2.3 uses 1-based labels). The eight pixel cells follow `A + 2*B + 4*R`. Inside each `.npz` packet, `base` holds total pixel counts per cell, `backup` holds observed alternative foreground counts (`-1` when hidden), `area` and `overlap` store optional summaries (`-1` when omitted), `s` gives initial annotator signs, `S` marks the primary certificate, and `margin_milli` is tolerance $\delta$ in thousandths. Numerical sweeps use signed 64-bit integers at scale $10^{12}$.

The archival timing runs were executed on Windows with Python 3.11.15, NumPy 2.2.6, and Zig 0.14.1 (model inference used an NVIDIA GeForce RTX 4060 Laptop GPU; all verification scripts run on CPU).

## License

All original Python and C source files in `original/` and `scripts/` are released under the [MIT License](LICENSE). Upstream datasets remain governed by their respective providers' licenses (see [DATA.md](DATA.md)).
