# Masked proxy-LB (experiment 0 in EXPERIMENTS.md)

The proxy runs the full v66ag pipeline (0.521 public) on labelled panels. Each molecule's library evidence is hidden according to a simulated novelty class, so local changes can be judged on something closer to the hidden test.

## Panels (`out/<panel>/`, Kaggle dataset `meherdeepak2005/casmi26-proxy-panels`)

| Panel | Molecules | Spectra | Class 1 / 2 / 3 | Notes |
|---|---:|---:|---|---|
| `vis400` | 400 | 1,213 | 2 / 276 / 122 | The visible test. Labels were recovered by exact spectrum-key match: every spectrum is an enveda-180 row. Only 5 of the 400 molecules have spectra in public libraries, so this panel tests classes 2 and 3. |
| `np250` | 250 | 1,184 | 76 / 85 / 89 | enveda-np-examples. All have public-library spectra, so this panel supplies the class-1 cases and natural-product chemistry. |

The class is fixed per identity group by `sha256('casmi26-proxy-v1|<group>')`. About 30% are class 3, and about 25% are class 1 where that is possible. Identity groups come from the identity-disjoint folds (`data/folds/...`) and join stored keys with scorer keys, so tautomer aliases are masked together.

## What is masked (`proxy_setup.py`, run as the kernel's first cell)

All 47 `/kaggle/input` literals, across all 131 embedded code layers, are rewritten to `/tmp/pxin`. The layers include lzma bodies, the base64 frozen 0.465 notebook and file payloads, and every SHA guard is recomputed (`layers_lib.py`). `/tmp/pxin` mirrors the inputs with these replacements:

| Source | Class 2/3 (`scope=all`) | Class 1 (`scope=enveda`) |
|---|---|---|
| competition `train.parquet` | every row of the identity group dropped | only enveda-180 / enveda-np-examples rows dropped |
| MassBank harmonized `spectra.parquet` | rows dropped | kept |
| GNPS extlib `ext_meta` + `ext_in` | key renamed, intensities zeroed | kept |
| ext2 flat library (if attached) | spectra zeroed | kept |
| `train_structs.parquet` + aligned `train_*.npy` | key renamed, rows zeroed | kept |
| competition `test.parquet`, `sample_submission.csv` | replaced by the panel | |

Class 3 is simulated **after** the run in `score_proxy.py`: a truth hit only counts if the analog channel generated it. Rewriting the PubChem/COCONUT/LOTUS candidate stores would have meant editing several multi-GB aligned arrays.

## Known leaks (fixed across arms, so paired deltas stay usable)

- Pretrained third-party models (v4b/v3 FPNets, rankers, scorer v80, LightGBM, ICEBERG/GLACIER) were trained on all of `train.parquet`. Absolute proxy scores are therefore optimistic, especially class 2.
- Precomputed `fe_v4/res/analog_struct/train_*` and fragnet tables were not masked.
- Our own models (Spec2Mol-R, Graph d5/d7) saw these molecules in training unless they are retrained on a split that excludes them.

## Run and score

```bash
python analysis/proxy/build_panel.py           # panels (deterministic)
python analysis/proxy/make_proxy_kernel.py     # kernels/proxy_vis400, kernels/proxy_np250
kaggle kernels push -p kernels/proxy_vis400; kaggle kernels push -p kernels/proxy_np250
kaggle kernels output meherdeepak2005/casmi26-proxy-v66ag-vis400 -p runs/proxy_vis400
python analysis/proxy/score_proxy.py --panel vis400 --sub runs/proxy_vis400/submission.csv \
    --analog runs/proxy_vis400/analog_cands.json [--vs other.csv]
```

`proxy_capture/stage_outputs.tar.gz` holds every `submission_pre_*.csv` stage snapshot plus the candidate feature tables. Overlay and reranker experiments are replayed on these without rerunning the pipeline.

## Calibration (do this before trusting the proxy)

These moves can be replayed from one run's captures:
- v66ag final vs. v66ag + 3-model overlay (public LB −0.019).
- Before vs. after the ICE+GL stage (`submission_pre_*` snapshots; compare with 59457269 at 0.498).
- Overlay fusion with rank 1 locked vs. rank 1 free (D-style, −0.049 on the B base).

The proxy is trusted only if it reproduces the sign of these moves. Public-LB deltas are themselves about ±0.01 noisy, so a matching sign is weak evidence and a mismatch on a large move is strong evidence.
