# Enveda CASMI 2026 — Mass Spectrometry Structure Identification

**Permanent Project Memory & Engineering Playbook**  
**Last Updated:** 2026-12-05  
**Target:** `>= 0.530` MRR@25 (Medal / Gold range `0.531+`; Public baseline `0.521` `v66ag_repro`; Top 10 `~0.543`; #1 `~0.573`)

| Field | Current Value |
| :--- | :--- |
| **Metric** | **MRR@25** (Rank 1 = `1.00`, Rank 2 = `0.50`, Rank 25 = `0.04`) |
| **Deadlines** | Entry / Team Merger: **Dec 7, 2026** \| Final Submission: **Dec 14, 2026** |
| **Compute Constraints** | Kaggle offline notebook (`<= 9h` hard cap; target `<= 8.0h`); RunPod RTX 5090 (`$1.39/hr`, **`$0.6801`** remaining) |
| **Hard Rule** | **Zero NIST data or NIST-trained model weights permitted** (always verify open-source checkpoint provenance) |
| **Current Live Submission** | `meherdeepak2005/casmi26-graph-ensemble` v1 — Ref **`59395111`** (`PENDING` on top of `0.521` `v66ag_repro`) |
| **Published Kaggle Dataset** | `meherdeepak2005/casmi26-graph-ensemble-assets` |

---

## 1. Test-Set Ground Truth & Novelty Structure

Verified directly from `data/test.parquet` and competition specifications:

* **Volume & Instrument:** **`400` unique molecules / `1,213` spectra**, **100% Bruker timsTOF** (median ~3 spectra/molecule; mass 157–1,159 Da, median 348 Da). Instrument conditioning cannot help on test; MassBank spectra in local validation do **not** represent test.
* **LB Split (Shake-up Risk):** Public LB is only **~31% (~124 molecules)**; Private LB is **~69% (~276 molecules)**. A single molecule flipping between Rank 2 and Rank 1 shifts Public LB by **`±0.004`** (`0.5 / 124`). **Never tune fusion weights or thresholds by hill-climbing Public LB.**
* **Adduct Distribution (`test.parquet`, `n = 1,213`):**

| Adduct | Spectra | Share | Pipeline Note |
| :--- | :---: | :---: | :--- |
| `[M+H]+` | 959 | 79.1% | Well-covered by `ICEBERG` + `GLACIER` |
| `[M-H]-` | 193 | 15.9% | **Under-served** by `v66ag` Cell 42 (`GLACIER H1N1` is positive-mode only) |
| `[M+CH2O2-H]-` (Formate) | 31 | 2.6% | **Audit required:** P505 had a `[M+HCOO]-` label bug causing a ~46 Da neutral-mass error on library lookup |
| `[M+Na]+` | 22 | 1.8% | Standard positive proxy |
| Other | 8 | 0.7% | — |
| **Total Negative Mode** | **226** | **18.6%** | High-leverage regime for `Graph+FP` & `FIORA-OS` weighting |

* **Hidden Novelty Classes (Undisclosed Exact Split, Estimated from LB Dynamics):**
  * **Class 1 (~20–30%):** Public reference spectra exist (`v66ag` direct overlay already scores `~0.85–0.95`; locked via `direct >= 0.80`).
  * **Class 2 (~45–55%):** Structure exists in PubChem / COCONUT / LOTUS, no public reference spectrum (**primary addressable slice** for upstream recall + positional-isomer reranking).
  * **Class 3 (~15–30%):** Truly novel natural products absent from public structure databases (pure retrieval scores **`0.000`**; addressable only via analog / seeded generation).

---

## 2. Core Problem Diagnosis (What Matters vs. Dead Ends)

### Where MRR@25 Is Actually Lost
1. **Positional isomers dominate error (80–88% of lost MRR):**
   * Different molecular formula: ~2% of lost MRR (essentially solved).
   * Same formula, different ring layout: `spec2mol_r` already wins **99.2%** of the time.
   * Same formula, **same scaffold (positional isomers)**: win rate drops to **81.7%**.
2. **Why fingerprints alone fail on positional isomers:** `Morgan r2 + MACCS` chops a molecule into 2-bond local pieces ("bag of pieces"), losing global bond-hop distances (e.g., whether `-OH` and `C=O` are 2 hops apart for an easy `H2O` loss vs. 7 hops apart across the scaffold).
3. **Why 2D GNNs complement fingerprints:** Operating on the heavy-atom graph (`C, O, N, ...` with implicit `num_H` node features), 5–7 hop message passing resolves global scaffold wiring and substituent placement that radius-2 fingerprints miss.
4. **Why heavy forward simulators (`ICEBERG` / `GLACIER`) beat standalone bi-encoders on Top-1:** Dual-encoders compress a molecule into one static vector *before* seeing peaks; forward simulators cut the 2D graph explicitly and match predicted fragment peaks directly against the query spectrum.

### Confirmed Dead Ends (Do Not Revisit)
* **Scaling to a 30M-parameter single retriever:** `spec2mol_r` is generalization- and physics-limited (holdout plateaus at 1–1.5h while train loss drops 6×). Bigger models memorize synthetic training scaffolds faster.
* **Uni-Mol (3D conformers):** Ran locally and showed no advantage on ring-difference misses (`54%` vs. Morgan, CI `46–62%`); too slow for broad retrieval and doesn't solve cross-modal alignment.
* **MolFormer live in Kaggle:** Incompatible with Kaggle's preinstalled `transformers` version.
* **Training LightGBM `lambdarank` on `250` NP examples:** P505 already places ~95% at Rank 1–2 (likely training overlap), leaving only 6–12 informative queries per fold (pure noise).
* **Blindly expanding Stage-3 (`ICE+GL`) shortlist to 300–400:** Blows past Kaggle's 9h GPU cap *and* introduces synthetic decoy overload (MIT's FOAM study showed 95.2% of formula-constrained searches produce same-formula decoys matching or beating true forward scores). Keep wide search in Stage 1 (`< 45s`) and narrow/adaptive shortlists in Stage 3.
* **Blind de novo generation from scratch:** Exact-match Top-1 is too low (~2–3% on benchmarks). Use **seeded enzymatic analog enumeration** filtered by fast `Graph+FP` and verified by `ICE+GL`.

---

## 3. Systems & Modeling Advancements Completed (Dec 5, 2026)

### 3.1 Data Preparation Fix (`>2,700s` Timeout → `389.1s`)
* **Root cause:** Unbounded RDKit tautomer canonicalization stalled Kaggle training kernels.
* **Fix (`kernels/nnboost_graph/src/train_graph_sweep.py`):** Bounded `TautomerEnumerator` (`SetMaxTautomers(16)`, `SetMaxTransforms(32)`, stereo disabled) enforcing canonical-tautomer InChIKey-14 disjointness across `train` / `stop` / `audit`.
* **Artifact (`prepared.pt`, `3.9 GB`):** `268,153` molecules (`266,403` train / `750` stop / `500` audit), `1,172,926` spectra, `0` invalid features, `10/10` graph contract tests passed.

### 3.2 GPU-Resident Compiled GNN Trainer
* Loaded all fingerprints, descriptors, spectra (`spec_store`), and flattened molecular graphs (`g_store`) directly onto CUDA (`3.12 GB` resident VRAM) with vectorized GPU batch assembly (`MAX_ATOMS=65,536`, `MAX_EVAL_ATOMS=32,768`).
* Enabled `torch.set_float32_matmul_precision('high')`, `fp16` autocast, **Muon optimizer with QKClip**, and `torch.compile(net.encode_spectra, mode='default', dynamic=True)`:
  * `depth=5` (`6.10M` params, `4.87 GB` peak VRAM): **`~33.5 ms/step`** on RTX 5090.
  * `depth=7` (`6.77M` params, `5.31 GB` peak VRAM): **`~38.7 ms/step`** on RTX 5090.

### 3.3 Controlled Model Benchmarks

| Model | Params / Budget | `stop` MRR@25 (`n=750`) | `stop` NP-250 | `stop` TIMS-500 | Unseen `audit` MRR@25 (`n=500` timsTOF) | `audit` Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`spec2mol_r_v1`** (FP only) | `8.10M` / `255.8m` (`120k`, `B=256`, AdamW) | — | **`0.7422`** | `0.9064` (max `0.9091`) | — | — |
| **`Graph-d5`** (No FP bits) | `6.10M` / `16.73m` (`26k`, best `20k`, `B=64`, Muon) | **`0.8183`** (ctrl `0.4810`) | `0.6282` | `0.9134` | `0.8959` (ctrl `0.5519`) | `83.20%` |
| **`Graph-d7`** (No FP bits) | `6.77M` / `20.05m` (`28k`, best `26k`, `B=64`, Muon) | `0.8111` (ctrl `0.4719`) | `0.6001` | **`0.9167`** | **`0.9164`** (ctrl `0.5471`) | **`86.00%`** |

* **Graph ablation proof:** Zeroing the graph branch in `depth=7` crashes `audit` MRR@25 from `0.9164` → `0.5471` (`246` Top-1 rescues vs. `9` breaks).
* **Depth scaling proof:** `depth=7 > depth=5` lifted unseen timsTOF `audit` by **`+0.0205`** (`46` paired wins vs. `25` losses), beating `spec2mol_r_v1` in `20m` instead of `4.25h`.
* **Why standalone Graph trailed on Natural Products (`0.60–0.63` vs `0.742`):** Six identified confounders vs. `spec2mol_r_v1`:
  1. Removed binary FP bits from `encode_molecules`.
  2. Lacked on-the-fly spectrum $m/z$ + log-intensity jitter (`augment=True`).
  3. ~18× fewer contrastive query updates (`B=64 / 28k` vs `B=256 / 120k`).
  4. Heavy synthetic bias (`enveda-180` dominates `train.parquet`).
  5. Capped spectra at `6 tims + 6 other` and molecules at `256` atoms.
  6. Evaluated on timsTOF-only queries.

### 3.4 Multi-Scale Ensemble Breakthrough (`NP-238` across `268,153`-Structure Catalogue)
Evaluated via `analysis/compare_retrieval.py` on `238` alias-free `enveda-np-examples` timsTOF queries:

| Configuration | 5 ppm MRR@25 (`Top-1`) | 10 ppm MRR@25 (`Top-1`) | 20 ppm MRR@25 (`Top-1`) |
| :--- | :---: | :---: | :---: |
| `Graph-d5` alone | `0.7087` (`136`) | `0.6984` (`129`) | `0.6791` (`125`) |
| `Graph-d7` alone | `0.7079` (`139`) | `0.7033` (`136`) | `0.6737` (`127`) |
| `spec2mol_r_v1` (`old`) alone | `0.7404` (`143`) | `0.7554` (`146`) | `0.7494` (`144`) |
| **3-Model Z-Score (`0.4 old + 0.3 d7 + 0.3 d5`)** | **`0.7729` (`154`)** | **`0.7880` (`156`)** | **`0.7744` (`151`)** |
| **Net Gain Over Best Single Model** | **`+0.0325` (`+11`)** | **`+0.0326` (`+10`)** | **`+0.0250` (`+7`)** |

* **Why this works ("asymmetric complementarity"):** `spec2mol_r_v1` is an OOD-robust local motif detector; `Graph-d5` captures mid-range topology; `Graph-d7` resolves full-scaffold multi-hop positional rearrangements.
* **Shortlist fusion test:** On Top-25 leader-safe RRF (`W_TOP=0.25, W_MID=0.75, RRF_K=3.0`), ensemble lifted MRR@25 from `0.6317` → **`0.6758`**.

### 3.5 Fast Inference Engine (`kernels/graph_ensemble/ensemble_infer.py`)
* Global SMILES deduplication + parallel `fork` CPU RDKit featurization; single-pass spectrum prep (`nmeta=8` & `nmeta=12`); atom-count-sorted GPU `fp16` graph batching (`MAX_ATOMS=32,768`, `max_graphs=256`); resident GPU matmul scoring.
* **Measured speed:** `13.38s` full-400 local CPU; **`9.445s`** Kaggle T4 smoke (`feat_s: 1.588s`, `spec_s: 6.285s`, `mol_s: 0.261s`, `rank_s: 0.047s`); **`~15–30s`** projected on full hidden test (`<0.15%` of ~7h pipeline).
* **Current limitation of Ref `59395111`:** Post-hoc Top-25 reranker only (`sorted(new) == sorted(orig)`). Realistic net LB expectation for v1 is `-0.003` to `+0.007` (`0.518–0.528`); the major lift (`+0.010` to `+0.025`) requires upstream injection, NP-calibrated Hybrid training, regime-gated fusion, and novel-analog scoring.

---

## 4. `v66ag_repro` (`0.521`) Audit & High-Leverage Shortcuts

Inspecting `v66ag_repro` (`kernels/v66ag_repro/casmi26-nnboost-v66ag-repro.ipynb` and `analog_core.py`) revealed three major unexploited opportunities:

1. **Ready-Made Novel-Analog Pool (`analog_cands.json`):** `analog_core.py` **already generates up to `200` enzymatic analogs per molecule** across **36 biotransformations** (`±Me`, `±OH`, `±H2`, `±Hex`, `±Prenyl`, `±Ac`, etc.) covering **`290` test molecules**—**but `v66ag` never scores that 200-candidate pool with `Graph+FP` or feeds its top neural picks into `ICE+GL`.**
2. **Negative-Mode Forward Gap (`226 / 1,213` = `18.6%` of test):** Cell 42 (`GLACIER H1N1`) only runs `[M+H]+` (+ `[M+NH4]+` / `[M-H2O+H]+` proxies). Negative-mode (`[M-H]-` and `[M+CH2O2-H]-`) spectra are under-served by forward simulation, making them prime targets for `Hybrid+Graph` weighting and `FIORA-OS`.
3. **Formate Adduct Audit:** Verify `[M+CH2O2-H]-` (`31` rows) vs. `[M+HCOO]-` handling across `ExtLib`, `N-1c`, and `Stage 7` inside `v66ag_repro` (patch immediately if it inherited P505's ~46 Da bug).

---

## 5. Concrete Execution Plan (Dec 5 – Dec 14)

### Step 1: Audit `59395111`, `v66ag_repro` Gaps, & Masked-Truth Novelty Validation (`$0` Cost)
1. **Score calibration:** Record Ref `59395111` LB result vs. `0.521` (do not overreact to `±0.004` noise).
2. **`v66ag_repro` compliance & bug audit:**
   * Verify `[M+CH2O2-H]-` vs. `[M+HCOO]-` handling in `ExtLib` / `N-1c` / `Stage 7`.
   * Confirm zero NIST-derived external datasets or checkpoints in attached Kaggle inputs.
   * Identify exact upstream insertion point before Cell 42 (`ICE+GL`).
3. **Dump 6-bucket recall diagnostic:** On `NP-238` and an InChIKey-14-disjoint `enveda-180` timsTOF split (stratified by test adducts), log counts for: `Not in DB`, `Rank 1`, `Ranks 2–10`, `Ranks 11–25`, `Ranks 26–100`, `Ranks >100`.
4. **Local masked-truth validation for Class 3 novelty:** Delete the ground-truth `inchikey14` from `compare_retrieval.py`'s catalogue for the `238` NP queries, run `analog_gen.py` + `Graph+FP` scoring on generated regioisomers, and measure Top-1 / Top-5 / Top-25 recovery on "artificially novel" NPs before modifying Kaggle inference.

### Step 2: Train and evaluate `HybridGraphSpecMol`

The RunPod launcher downloads the parquet directly to the instance, builds the 6 timsTOF / 24 other-spectrum cache there, and trains on the GPU. It validates the dataset, cache settings, and source files on reuse. The Kaggle hybrid package has a separate kernel identity.
1. **Hybrid Architecture:** Concatenate **`3,239` FP bits + `7`-hop GNN + `24` RDKit descriptors** inside `encode_molecules`.
2. **Noisy Student Regularization (Preventing Modality Laziness & OOD Overfit):**
   * **40% FP bit-dropout** + **20% full-FP zeroing** (forces GNN branch to keep learning topology).
   * **On-the-fly spectrum jitter** inside the GPU loop: `±3 ppm` $m/z$ noise, multiplicative log-intensity jitter, 10–20% low-intensity peak dropout.
   * Target **`BATCH=128, NEGS=24`**. Peak VRAM and throughput still need verification on the target GPU.
   * Optional: light `0.15 * KL` soft-ranking regularization from the frozen 3-model ensemble over hard negatives (keep the full multi-model ensemble at inference; do **not** discard `Spec2Mol-R` or pure `Graph-d7` since inference is `<45s`).
3. **Two-Checkpoint Run & Strict Gate:**
   * Train **`hybrid_base`**, then fine-tune with **4× weight on retained non-`enveda-180` spectra**. The stopping split selects the final checkpoint and can retain the base weights. Each stage preserves its own reports.
   * **Acceptance gate:** On 500 reserved `enveda-180` timsTOF identities, compare the existing `0.40 Spec2Mol-R + 0.30 Graph-d7 + 0.30 Graph-d5` blend against the same blend with Hybrid in the Graph-d5 slot. Use identical 10 ppm measured-mass pools and report paired MRR@25, its bootstrap interval, and top-1 rescues and breaks. The legacy NP-238 score of 0.7880 is a development reference. The new panel measures timsTOF retrieval, and legacy Spec2Mol-R exposure to its identities is unverified.
4. **Optional Stretch (If Extra GPU Time Available):** Reverse pseudo-labeling of ~100k–150k unseen LOTUS/COCONUT NPs using **`FIORA-OS`** (open-source MSnLib v7 weights—strictly non-NIST) across multiple CEs and both polarities (`[M+H]+` and `[M-H]-`), co-trained at `0.35–0.50` weight before real-data NP cooldown.

On RunPod, launch with Kaggle credentials for the direct download. Preparation runs on the host CPU. The launcher prints a fresh run directory and reuses a validated cache across runs on the same storage.

```bash
bash kernels/nnboost_graph/runpod_hybrid.sh
```

For Kaggle, the push directory is `kernels/nnboost_graph/hybrid_kaggle`.

After the two stages finish, copy both checkpoints and their `*_result.json` files together with `split.json` and `retrieval_catalogue.npz` to a local run directory. Run the comparison once on the stop-selected checkpoint before using the held-out results to make a decision.

```bash
python analysis/evaluate_hybrid_holdout.py \
  --run-dir runs/hybrid_completed --train data/train.parquet \
  --output analysis/out/hybrid_completed-retrieval.json
```

### Step 3: Upgrade Inference Fusion & Upstream Injection (`ensemble_infer.py`)
1. **Replace Flat Post-Hoc RRF with Margin- & Regime-Gated Fusion:**
   * Lock Rank 1 whenever `direct >= 0.80` (`ExtLib`) or `ICE+GL` Rank-1 vs. Rank-2 margin is decisive.
   * Shift weight toward `Hybrid + Graph` ensemble specifically on:
     * **(a)** Negative-mode & formate queries (`226 / 1,213` = `18.6%` of test).
     * **(b)** High-mass natural products / glycosides (`>500 Da`).
     * **(c)** Tight positional-isomer ties (`ICE+GL` gap `< 0.02`).
2. **Move Upstream (Before Cell 42 `ICE+GL`):**
   * Score Stage-1 candidate pools with the fast 4-model ensemble (`< 45s`) *before* `ICE+GL` runs.
   * Use adaptive shortlist sizing (smaller shortlist on `direct >= 0.80` hits, wider Top-35/45 shortlist on uncertain queries) so rescued Class-2 isomers enter `ICE+GL` within the 8h budget.
3. **Optional Orthogonal 3rd Forward Reranker — `FIORA-OS`:**
   * If time permits, benchmark batched PyTorch **`FIORA-OS`** (`BAMeScience/fiora` April 2026 MSnLib v7 open weights—**never** 2025 NIST weights) on Top-25 `[M+H]+` and `[M-H]-` candidates. Tune its weight **exclusively** on an InChIKey-14-disjoint `enveda-180` timsTOF split.

### Step 4: Wire Fast `Graph+FP` Novel-Analog Filter (`analog_cands.json` → `ICE+GL` / Tail `18–25`)
1. **Trigger on Novelty Suspects:** Queries with `direct < 0.70` and weak best DB `ICE+GL` forward similarity.
2. **Zero-Prior Neural Screening (`< 0.5s` on T4):** Score all `~200` already-generated analogs in `analog_cands.json` using our pure-structure `Graph+FP` ensemble (unaffected by zero PubChem/LOTUS citation priors).
3. **Forward Verification & Asymmetric Insertion:**
   * Pass the **Top 5–10** neural-screened analogs into `ICE+GL` alongside retrieved DB candidates.
   * **Promote to Ranks 1–5** *only* if `ICE+GL` forward similarity strictly beats the best DB candidate by a verified margin.
   * Otherwise inject Top 3–5 novel analogs into **tail slots `18–25`** (near-zero downside to Ranks 1–15, pure upside on Class 3 novel molecules).

---

## 6. Validation, Pacing & Anti-Shakeup Protocol

* **Split Validation by Signal Type:**
  * *Pure spectral weights (`FIORA-OS`, `Graph+FP`, margin gates):* Tune on an InChIKey-14-disjoint, adduct-stratified **`1,000`-molecule `enveda-180` timsTOF holdout**.
  * *Natural-product generalization & novelty recovery:* Gate on **`NP-238`** (and masked-truth `NP-238`).
  * *Public LB (`~124` molecules):* Milestone sanity check only (**1–2 submissions/day max**).
* **Runtime & Determinism Checks:** Keep full hidden-test runtime `<= 8.0h`; assert exact `molecule_id` order, `<= 25` valid non-empty deduplicated SMILES per row, zero NaNs.
* **Final 2 Submissions (Dec 14):**
  * **Sub A (Conservative / Anti-Shakeup):** `v66ag_repro` + formate fix + upstream 4-model `Hybrid+Graph` ensemble + regime/margin-gated fusion + tail-only novel injection (`18–25`).
  * **Sub B (High-Upside):** Same stack + forward-verified Class-3 novel promotion (Ranks `1–5` on clear margin) + `FIORA-OS` negative-mode reranking (if validated locally).

---

## 7. Key Open-Source Models & Literature Reference

| Model / Paper | Core Idea Relevant to Our Pipeline |
| :--- | :--- |
| **GLACIER** (`coleygroup/ms-pred`, 2026) | Graphormer (2D shortest-path hop bias + edge-path encoding) + single-pass multi-breakpoint subgraph fragmentation. |
| **ICEBERG 2.1** (`coleygroup/ms-pred`, 2026) | 2-stage fragmentation DAG + Set Transformer intensities; strong forward verifier. |
| **FIORA-OS** (`BAMeScience/fiora`, Apr 2026) | Edge-level local bond-cleavage GNN trained strictly on open **MSnLib v7** (zero NIST); native `[M-H]-` and continuous CE support. |
| **FOAM** (Coley Lab, Feb 2026, `arXiv:2602.07709`) | Seeded formula-constrained iterative optimization with ICEBERG; proved 95.2% decoy collision rate → forward verification + priors are mandatory. |
| **FRIGID** (Coley Lab, ICML 2026, `arXiv:2604.16648`) | Masked SAFE diffusion + ICEBERG per-atom consistency masking for targeted regioisomer edits. |
| **FLARE / MVP / JESTR** (Hassoun Lab, 2025–2026) | Progression from global dual-encoders to multi-view (graph + r5 FP + consensus spectra) and fine-grained peak-to-substructure alignment. |
| **DeepMet** (Skinnider et al., *Nature*, Jan 2026) | Generating biosynthetically plausible virtual metabolites to expand candidate space. |
| **Gupta & Skinnider** (bioRxiv May 2026) | Demonstrated structure-only biological priors retrieve 26.9% Top-1 without spectra—explaining why calibrated NP priors break positional-isomer ties. |

---

## 8. Key Repository Files & Artifacts

* `kernels/nnboost_graph/src/train_graph_sweep.py` — Bounded tautomer prep + GPU-resident compiled Muon GNN trainer (upgrade target for `HybridGraphSpecMol`).
* `kernels/train_spec2mol/casmi26-spec2mol-r/train_spec2mol_r.py` — Baseline FP dual-encoder (`spec2mol_r_v1`) with `augment=True` reference logic.
* `kernels/graph_ensemble/ensemble_infer.py` — Speed-optimized T4 inference & fusion engine (`~9.4s` smoke / `~15–30s` hidden test).
* `kernels/graph_ensemble/casmi26-graph-ensemble.ipynb` — Kaggle submission kernel (`v1`, Ref `59395111`).
* `kernels/v66ag_repro/casmi26-nnboost-v66ag-repro.ipynb` — `0.521` base pipeline (audit formate handling, Cell 42 negative-mode gap, and `analog_cands.json` hook).
* `analysis/compare_retrieval.py` and `analysis/out/retrieval_comparison.json` record the 238-query NP development benchmark. `analysis/evaluate_hybrid_holdout.py` runs the independent Hybrid checkpoint comparison at 10 ppm.
* `runs/nnboost_graph_v1/` & `runs/nnboost_graph_d7/` — Checkpoints (`graph_best.pt`), splits (`split.json`), and paired audits.
