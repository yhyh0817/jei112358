# Verifying minimum disclosure in two-annotator image segmentation benchmarks

This repository accompanies the research manuscript of the same title. The code asks whether a reader can verify the minimum number of annotation checks required to certify a ranking and also verify that the organizer disclosed as few records as possible.

The six-image example holds the minimum number of checks at three. The smallest disclosure drops from four records to three only at an interior value of the hidden loss.

![Six-image counterexample with a constant check count and a smaller disclosure at one interior value](reference/fig1-toy.png)

## Reproduce the results

Use Python 3.11 or later with assertions enabled. Run these commands from the repository root. The first three checks use only the Python standard library.

```sh
python -B scripts/verify_results.py
python -B scripts/demo.py
python -B scripts/check_setting33.py
```

For exhaustive enumeration and plotting, install the dependencies in a Python environment of your choice.

```sh
python -m pip install -r requirements.txt
python -B scripts/finite_domains.py
python -B scripts/figures.py --out plots
```

| Task | Required input | Expected result |
| --- | --- | --- |
| Recompute reported totals and paired statistics | [43 archived outputs](results/index.json) | Tables 1–5 and S1, including 96 stable settings out of 108 |
| Enumerate the two finite pixel grids | NumPy | 49,008 comparable states and 9,769 local misses |
| Compare the batched and cached algorithms on the six-image example | NumPy and a C17 compiler | Agreement on all 12 triples, with four feasible exchanges |
| Redraw Figs. 1, 3 and 4 | NumPy and Matplotlib | PDF and PNG files matching the [reference plots](reference/) in the tested environment |
| Check the arithmetic in Fig. 2(c) | [Setting 33 values](reference/setting33.json) and archived CSVs | Both reported witnesses fall inside the admissible interval |
| Recompute all numerical intervals or reconstruct the spatial contours in Fig. 2 | Separately obtained inputs | See [data provenance and reconstruction](DATA.md) and the optional replay instructions below |

The snapshot is dated 13 December 2026. [DATA.md](DATA.md) documents the four datasets, preprocessing, splits, training and evaluation. [inputs.csv](inputs.csv) lists 4,686 source files, URLs, sizes and checksums for the earlier datasets. The Chákṣu test archive has a separate checksum in the data guide. The repository contains research code, numerical results and scripts. Source images, expert masks, weights, private count packets and executables are excluded.

## Verification details

Use a writable checkout. After dependency installation, the verification commands work offline. Keep assertions enabled and avoid `-O`.

1. `verify_results.py` uses the standard library. It checks SHA-256 digests of 43 archived output files against `results/index.json`, re-aggregates the main tables and Table S1, and checks the sensitivity, rounding and paired timing results. This tests consistency of saved outputs. It cannot establish their provenance by itself.
2. `demo.py` uses the standard library for the six-image example. Savings 0 through 8 on the hidden row all keep K at 3. Only saving 6 reduces J from 4 to 3.
3. `finite_domains.py` requires NumPy. It generates all masks in the two small grids, checks the archived score frequencies, enumerates 20 permitted switches and 64 disclosure subsets, then groups tables that agree on the visible observations. It reports 10,535 and 38,473 comparable states. The program computes the truth without loading the interval implementation. It counts 2,150 and 7,619 local misses, respectively. This verifies the finite-domain reference calculation. The historical three-way implementation comparison is in `original/seg-audit-v4/tests/pixel_universe.py`.
4. `figures.py` requires NumPy and Matplotlib. It writes vector PDFs and 450 dpi PNGs of Figs. 1, 3 and 4. Add `--zh` for the Chinese labels, which use Microsoft YaHei. Figure 2 requires separately authorized spatial inputs, as described below.

The archival timing environment is listed in `results/v3_environment.json`. Windows, Python 3.11.15, NumPy 2.2.6 and Zig 0.14.1 were used for the numerical study. The release checks also ran with Python 3.14.6, NumPy 2.5.1 and Matplotlib 3.11.1 on Windows. Package and font versions can change rendered files and timings. The experiment used one Windows laptop. The confirmation models ran on a GeForce RTX 4060 Laptop GPU. No GPU is needed by the portable scripts.

### The worked example in Fig. 2

`python -B scripts/check_setting33.py` links the confirmation, spatial and count-witness records for setting 33. Records 41 and 63 are replaced by record 66. The archived count witness and the contour selected by the separate shape search have distinct losses. Both fit the same interval. The original table has a minimum of 157 records. On a compatible completion, 156 suffice to certify the same 151 checks. The script checks these relationships from the archived outputs. Recomputing the bounds from pixel counts requires the separately held input packet.

## Rebuild the numerical kernel

Use a C17 compiler with GNU-style arguments. The script builds a shared library named `build/cache/sweep.dll`. A shared object can have this filename on other platforms, but the packaged build was only tested on Windows. With Zig on the path, run

```text
python -B scripts/demo.py --build --cc "zig cc"
```

An absolute path to `zig.exe` is also accepted. With a compatible C compiler use `--cc cc`. The compiled test compares the batched bounds and a cached direct implementation for every deletion pair and verifies the four successful exchanges in the toy example. Keep the built library for the packet replay.

## Optional replay with separately held count packets

The following commands require 253 derived count packets and the count-witness log, held separately from this repository. If you have authorized access, set `ARCHIVE` in the examples to the parent directory containing the original `seg-audit*` research folders. Paths in `results/index.json` and inventory rows are relative to the original archive root. The paper uses the term *public* for information available to the simulated reviewer. This term does not indicate that a file has been posted on the internet.

```text
python -B scripts/demo.py --packet ARCHIVE/seg-audit-v3/packets/confirm/joint/33.npz
python -B scripts/replay_packets.py ARCHIVE
python -B scripts/replay_witnesses.py ARCHIVE
```

The first two commands require the compiled library. Setting 33 generates 1,812,408 triples and 67 feasible numerical ranges. The full replay verifies 253 file hashes and recomputes all nine counts in each of 506 directional rows. The two passes cover the same 235,737,242 triples. They may take several minutes. The last command uses NumPy and exact rational numbers without the library. It reselects the top savings at the relevant prices, verifies the 2,545 count vectors and their primary certificates, checks 1,314 conflicts, and enumerates the remaining three gaps. No solver is used to infer a new global minimum from a partial release.

The optional spatial example requires the full local V3 research directory, including the spatial inputs listed below. Keep the resulting contour arrays local.

```text
python -B scripts/extract_case.py ARCHIVE/seg-audit-v3 contours.npz
python -B scripts/figures.py --out plots --contours contours.npz
python -B scripts/figures.py --out plots-zh --zh --contours contours.npz
```

The extractor checks the two certificates and the exact moved indices. Its output contains two predictions, the initial mask, the constructed mask, two extremes, two cutoffs and the realized loss. The example requires `data/confirm_pred.npy`, `data/confirm_initial.npy`, `results/confirm_spatial.jsonl`, the original `packets/confirm/joint/33.npz` and both `33.npz` and `33.shape.npz` in `packets/confirm/geometry/strict`.

## Where to look

| Result | Files in `results` | What to check |
| --- | --- | --- |
| Table 1 and Fig. 2 | `v3_confirm_cases.csv`, `v4_final_candidate_cases.csv`, `v3_confirm_spatial_summary.csv` | 108 settings, 96 stable, 50 with J greater than K. Endpoints, interior-only and open form a partition of 50. |
| Table 2 | `v4_full_inventory.json`, `v4_ablation_cases.csv`, `v4_ablation_summary.csv` | `original_all` includes the eight development pilots. `original` omits them. The count table includes all 253 releases, including two without an insertion. |
| Count feasibility | `v4_full_witness_check.csv`, `v4_lattice_proof.json` | Join the three initially unverified rows to the enumeration by task, two deletions and insertion. Two distinct slots have 39,402 and 60 vectors. |
| Table 3 | `v3_external_sensitivity.csv`, `v3_external_model_sensitivity.csv`, `v3_camera_models.csv` | Record selection, reference reassignment and exclusion of U-Net comparisons. Rows reuse images. |
| Table 4 and Fig. 3 | `v4_full_policy_pairs.csv`, `v3_confirm_review.jsonl` | Keep `group=confirm` and `status=stable`. Each of 32 rows contains all three information policies. |
| Table 5 and Fig. 1 | `v4_pixel*`, `v4_full_exhaustive.json` | Two tailored finite domains and a separate randomized check. The failed initial construction remains available. |
| Figure 4 | `v4_timing_paired.csv`, `v4_timing_rounds.csv`, `v4_timing_summary.csv` | Keep positive `total` with `old8=0`. Use the per-release B/C total ratio over 243 releases. |
| Table S1 | `v2_grid_full_results.csv`, `v3_timing_paired.csv`, `v3_timing_independent.json` | Early fixed 99 and 104 releases. The later recovery analysis uses a different collection. |

## Packet and algorithm conventions

All archived image, task and row indices are zero-based, except the synthetic example labels in the paper. The eight cells are ordered by `A + 2*B + 4*R`. In a packet `base` counts all pixels per cell, `backup` gives the alternative foreground counts or a negative sentinel, `area` and `overlap` are constraints or negative sentinels, `s` gives the initial group signs, `S` is a primary certificate and `margin_milli` is the tolerance in thousandths. Each eye has its own cell vector. A person's two eyes switch together in the PAPILA analysis. Strict and outer rounding use integer units of 10 to the power −12. In the C implementation the strict lower boundary has already been incremented by one grid unit, so the reported integer endpoints are inclusive. The formula in the paper uses an open lower boundary before this conversion.

The program `original/seg-audit/tests/public_geometry.py` computes the extreme scores and checks a packet. The organizer works on complete counts in `seg-audit-v3/src/organize3.py` and the V1 private optimization routines. The outside reader uses V2 `outside.py`, `sweep.py`, `sweep.c`, `swap.c` and `realize.py`. The stronger cached baseline is `seg-audit-v4/src/cached.c`, which includes `sweep.c` and is linked with `swap.c`. The independent fixed-point first-witness comparison is in V3 `point.c`, `point.py` and `timing.py`. V4 `witness4.py` and `tests/witness_check.py` separate construction from verification.

## Study reconstruction and scope

[DATA.md](DATA.md) gives inputs, version identifiers, splits, data processing, the execution sequence and reproduction limits. `original/` contains source snapshots for scrutiny. Historical orchestrators expect their original paths, ancillary files, protocol hashes and run windows. They should not be executed on a frozen archive. The portable commands above use the selected numerical files directly. The package provides a replay of computations and source material for the study. It does not supply a one-command retraining or timing environment. Recreating the actual organizer optimum requires the corresponding original input data and reconstructed predictions.

OpenAI Codex assisted with algorithm development, software, experiment execution, validation, writing and figure scripts. See the manuscript and Supplementary Note S2 for the role of automation. The original providers specify the terms for use of their datasets. Dataset attribution and links are listed in [DATA.md](DATA.md).

## License

The original Python and C code in `original/` and `scripts/` is available under the [MIT License](LICENSE). If you redistribute the software, retain the copyright and permission notices.

The [data guide](DATA.md) lists the source datasets and their providers. Third-party datasets, annotations, and software dependencies retain their own terms. The MIT License applies to the software and its documentation and does not grant rights to the source data, research outputs, or manuscript.
