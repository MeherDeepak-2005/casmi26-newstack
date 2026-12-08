# Hybrid models and novel-structure completion: experiment plan

Written 2026-12-07. The final submission is due 2026-12-14, so 7 days remain. The order below follows that deadline.

## 0. What the repo already shows

| Fact | Source |
|---|---|
| Spec2Mol-R and the graph models were trained with different recipes. Spec2Mol-R used AdamW, B=256, 120k steps, spectrum augmentation and FP bits. Graph d5/d7 used Muon, B=64, 26–28k steps, no augmentation and **no FP bits**. Their scores therefore compare recipes as well as architectures. | `planofaction.md` §3.3 (six confounders) |
| The models are good at different things. FP wins on CHO-only, phenolics, acids, S/P and dual-mode spectra. d7 wins on >450 Da, alkaloids and N-heterocycles. d5 wins on halogens and negative-only spectra. | `REGIME_FINDINGS.md` §2 |
| A plain z-score blend of the three models already gives +0.033 MRR on NP-238 (0.788). | `planofaction.md` §3.4 |
| `HybridGraphSpecMol` is **already implemented**: GNN plus FP bits, 40% FP-bit dropout, 20% full-FP zeroing and on-GPU spectrum jitter. Only the data is prepared (`runs/hybrid_prepared`). It has never been trained. | `kernels/nnboost_graph/src/spec2mol_r_graph_model.py`, `train_graph_sweep.py` |
| Edit-step reachability with the true molecule removed (250 NP examples, 275k reference, 32 nearest parents, 46 rules): **1 edit: 191 (76%) · 2 edits: 19 (+8%) · unreachable within 2: 40 (16%)**. One-edit hits have a median of 6 same-formula alternatives. The most common edits are ±OH, ±OMe, ±Hex, ±Me and ±H2. | `analysis/out/novelty_panel.json` |

## 1. Fair comparison first (needed for every later step)

Train three arms in **the same trainer** (`train_graph_sweep.py`): same split, optimizer, batch, steps, augmentation and spectrum caps.

| Arm | How |
|---|---|
| FP-only | Hybrid with the graph branch zeroed, or a new `--arch fp` (small change) |
| Graph-only | `--arch graph` with augmentation on |
| Hybrid | `--arch hybrid` (default) |

The decision comes from the paired MRR@25 on the 500 audit identities and on NP-238 (`analysis/evaluate_hybrid_holdout.py`). If the Hybrid beats the 3-model blend, it replaces one slot. If it only matches the blend, the blend stays and the Hybrid becomes a 4th member.

Cost is about 20 min per arm on an RTX 5090. **RunPod had $0.68 left on Dec 5, which covers only about 30 min.** Use Kaggle T4/P100 time for this (about 1.5–2 h per arm, so all three fit in the weekly quota), or top up RunPod.

## 2. The four ideas, ranked for the remaining week

| # | Idea | Verdict | Why |
|---|---|---|---|
| 1 | **Hybrid** (FP + GNN in one tower) | **Do now** | It is already coded and needs only a fair 3-arm run. FP dropout stops the model from relying on bits alone and leaving the GNN untrained. |
| 2 | **Edit-distance completion** (your end goal) | **Do now, 1-edit first** | It targets the class-3 slice that retrieval scores 0 on. See §3. |
| 3 | **Attention fusion over several models** | Later, small version only | Train a learned per-candidate cross-attention over frozen model scores and regime features, **only on thousands of enveda-180 holdout queries**. Training it on NP-250 overfits (the LightGBM-on-NP-250 attempt already failed). Expected gain over the z-score blend is small, and noise is ±0.004 per molecule. |
| 4 | **Noisy Student** | Use the noise and distillation parts only | Classic Noisy Student needs *unlabeled in-domain* spectra. The only unlabeled timsTOF data is the hidden test, which can't be used at training time. What carries over: (a) the noise already in Hybrid (jitter, FP dropout) and (b) distilling the 3-model ensemble into the Hybrid (`0.15·KL` over hard negatives, `planofaction.md` §5 step 2). Pseudo-labelling COCONUT structures with FIORA-OS forward spectra is synthetic data, not Noisy Student, and is too slow for this week. |
| 5 | **More training data** | Low priority | MassSpecGym, GNPS, MassBank, MoNA and MSnLib are mostly **already in `train.parquet`** and would mostly add duplicates after InChIKey14 dedupe. Only newer MSnLib or GNPS releases add new spectra. For class 2, expanding the **candidate** database (COCONUT/LOTUS structures) matters more. ⚠️ **NIST, and any model trained on it, is banned for submissions.** Use it offline only, if at all. |

## 3. Novel-structure completion: masked-truth edit curriculum

The idea: hide the true molecule from the reference database, generate analogs of its nearest neighbours, and train the network to pick the truth among them.

### 3a. Measure before training ($0, CPU plus existing checkpoints)
On NP-238 with the truth removed, run `analog_gen` (the 46 rules from v66ag) on the 32 nearest parents. Score the pool with the existing ensemble. Report: truth in pool (expect about 76%), top-1, top-5 and MRR when the truth is in the pool, and pool size. This sets the baseline that any training must beat (`planofaction.md` §5 step 1.4).

#### Result (2026-12-08, `analysis/masked_edit_baseline.py` → `analysis/out/masked_edit_baseline.json`)

Setup: 238 NP queries, truth identity hidden from the 268k catalogue, 32 parents, 1 edit, 46 rules, 10 ppm.

| Parents | Truth generated | Median pool | Best model | top-1 | top-5 | top-25 | MRR@25 (all / if generated) |
|---|---:|---:|---|---:|---:|---:|---:|
| **blind** (one edit from the measured mass, ranked by Spec2Mol-R) | **183 (77%)** | 83 | Spec2Mol-R | 36 | 93 | 147 | **0.259** / 0.337 |
| blind | | | ensemble 0.4/0.3/0.3 | 25 | 89 | 155 | 0.229 / 0.298 |
| blind | | | Graph d7 / d5 | 16 / 12 | 49 / 55 | 139 / 129 | 0.141 / 0.138 |
| oracle (Tanimoto to the truth) | 186 (78%) | 13 | Spec2Mol-R | 56 | 130 | 176 | 0.365 / 0.467 |

- **Generation is not the bottleneck.** Label-blind parents reach the truth almost as often as oracle parents (183 vs. 186). 181 queries overlap, and blind finds 2 that oracle misses.
- **Ranking is.** When the truth is generated, it is top-1 only 20% of the time (36/183). Most generated pools are ±OH / ±OMe positional variants of the same parent: blind truth edits are −OH 40, +OH 30, ±Me(O) 26, ±H2 19.
- **The graph models are much worse than Spec2Mol-R on these regioisomer pools** (MRR 0.14 vs. 0.26), so the 0.4/0.3/0.3 ensemble is worse than Spec2Mol-R alone here. That is the opposite of NP-238 database retrieval, and it reflects the six recipe differences in §0. This is the target of §3b: train on these pools as hard negatives.
- Merged with the 10 ppm database pool (truth removed, median 12 candidates), an analog becomes top-1 in 95% of queries under Spec2Mol-R. Analogs therefore need a **novelty gate** before they touch ranks 1–17 for molecules that do have a database match.
- Current class-3 value: retrieval scores 0. Spec2Mol-R top-5 analogs in tail slots 18–25 would recover about 93/238 truths at about 1/20 each. Moving rank 1 needs the §3d gate.

### 3b. Training data
- For each training molecule M (enveda-180 + bio, keeping the same molecule-disjoint split):
  - Remove M **and its tautomer and stereo forms** (bounded TautomerEnumerator, InChIKey14) from the reference.
  - Find k=32 nearest parents and apply 1-edit rules.
  - Keep the query only if M is regenerated. Canonicalize the truth and the decoys **the same way** so the model can't learn "generated vs. real SMILES" artifacts.
- Loss: listwise softmax over the truth plus the generated pool. These are hard negatives, mostly regioisomers (±OH or OMe moved to another site), which is exactly the error class that loses 80–88% of MRR.
- Mix with the normal retrieval loss (about 30% of batches) so database retrieval doesn't regress.
- Initialise from the Hybrid checkpoint in §1.

### 3c. Curriculum
1. **1 edit**: train until the masked-truth NP-238 gain plateaus.
2. **2 edits**: fine-tune on the 1+2-edit pools. The pool grows about 50–100×, so cap it, for example by keeping the top-N 1-edit intermediates by model score before the second edit (beam search, not full enumeration).
3. **3 edits: skip.** At most 16% of molecules are left beyond 2 edits, and the data can't show how many of those 3 edits would reach. Each extra edit multiplies decoys, and FOAM found 95% same-formula decoy collisions on forward scores alone. Your intuition is right.

### 3d. Inference (safe insertion)
- Trigger only on novelty suspects: `direct < 0.70` and a weak best DB forward similarity.
- Send the top 5–10 analogs to ICE+GL. Promote one to ranks 1–5 **only** if its forward score beats the best DB candidate by a validated margin. Otherwise put the top 3–5 in **tail slots 18–25**, which has almost no downside for class 1/2.
- Use 2-edit candidates only when no 1-edit candidate passes the gate.

### Caveats
- The NP-250 molecules are probably class 1 (they have library spectra in other sources). Truly novel test molecules may be **farther** from their DB parents, so 76% is an upper bound on reachability.
- Learning NP plausibility from real-vs-generated is fine here, because test novel molecules are real natural products. Validate on the masked-truth panel, never on public LB.

## 4. Suggested schedule

| Day | Work |
|---|---|
| Dec 7–8 | §3a masked-truth baseline (CPU). Start the 3-arm fair run on Kaggle. |
| Dec 9 | Pick Hybrid vs. blend. Build the 1-edit training pools (CPU, cache to parquet). |
| Dec 10–11 | 1-edit fine-tune. Evaluate on masked NP-238. Optionally a capped 2-edit fine-tune. |
| Dec 12–13 | Wire gated tail injection into v66ag. Run the full-runtime check (≤8 h). |
| Dec 14 | Two final picks: conservative (tail-only injection) and high-upside (gated promotion). |
