# Pre-LightGBM shortlist replay

All three arms score the same Engine 1 candidates. The LightGBM arm uses the mean raw score from the four pinned boosters. Graph+FP uses the existing 0.40 Spec2Mol-R, 0.30 Graph-d7, and 0.30 Graph-d5 ensemble. The blend averages the within-query z-scores of raw LightGBM and Graph+FP with a fixed 50/50 weight. The replay evaluates the shortlist cut before popularity reordering and downstream channel fusion.

Each arm gets exactly `min(K, pool_size)` candidate–query forward requests at each cutoff. Defaults are 25, 40, and 60. A forward scorer can process the union once and share the same score wherever multiple arms select a candidate. Final replay ranks use that common forward score, with the candidate identity breaking ties. The report includes pool truth coverage, shortlist recall, paired rescues and losses, and bootstrap intervals. Requests measure model call counts. Runtime can still differ with molecule size or simulator coverage.

## Local development replay

Use the public `main_candidates.parquet` from the [Natural-Product Panel Benchmark](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark) and the matching `pool_meta.parquet` from the [v4g reproduction assets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets). The adapter joins the public no-reference scenario to the alias-filtered local natural-product query spectra. It verifies every retained pool index and key. Generated public rows with no SMILES are omitted from every arm and counted in `capture.json`. The historical FPNet and graph models may have seen this development panel.

```bash
python analysis/prepare_public_shortlist_replay.py \
  --public-panel-dir "$PUBLIC_PANEL_DIR" --pool-meta "$POOL_META" \
  --output-dir /tmp/shortlist_panel

python analysis/replay_pre_lightgbm.py \
  --candidates /tmp/shortlist_panel/candidates.parquet \
  --truth /tmp/shortlist_panel/truth.parquet \
  --spectra /tmp/shortlist_panel/spectra.parquet \
  --cohort 'Public no-reference panel, pool-backed development replay' \
  --fragment-proxy --output-dir analysis/out/shortlist_panel_replay
```

The optional local forward pass extracts and verifies the pinned MetFrag-lite scorer from the existing graph notebook. This result measures the ranking under that fragmentation proxy. ICEBERG and GLACIER require their own shared score export.

## Capture the full Engine 1 pool

Run the capture script in the pinned pipeline environment with the original assets mounted under `/kaggle/input`. The script verifies the source hashes, stops before simulation, and captures every raw candidate immediately after LightGBM scoring and before sorting. It retains both the full raw rows, including generated SMILES, and the production representative for each duplicate candidate key. The input query parquet needs the same spectrum columns as the competition test, with `molecule_id` present. Truth is supplied separately to the replay as a parquet with `molecule_id` and `candidate_id` in the engine key space. Supply all accepted equivalent keys as separate rows when applicable.

```bash
PYTHONHASHSEED=0 python analysis/capture_pre_lightgbm.py \
  --queries "$QUERY_PARQUET" --output-dir "$CAPTURE_DIR"

python analysis/replay_pre_lightgbm.py \
  --candidates "$CAPTURE_DIR/candidates.parquet" --truth "$TRUTH_PARQUET" \
  --spectra "$QUERY_PARQUET" --cohort 'Full Engine 1 capture' \
  --output-dir "$REPLAY_DIR"
```

For a labelled no-reference study, pass an independently filtered reference parquet with `--reference-train` and `--disable-external-reference`. Keep training exposure of the model checkpoints in the evaluation notes.

The first replay exports `forward_requests.parquet` and the selected candidates per arm. To add simulator results, score those exact requests once using a fixed forward pipeline, export `molecule_id`, `candidate_id`, and `forward_score`, and rerun using `$REPLAY_DIR/scored_candidates.parquet` as the candidate file, `--forward-scores`, and a fresh output directory. Use the same cutoff options and blend weight. The replay rejects incomplete scores for the union. Missing Graph+FP scores retain their candidate slots and get zero graph evidence in the blend.
