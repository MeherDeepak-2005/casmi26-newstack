# Experiment list and validation protocol

Written 2026-12-07. The final submission is due 2026-12-14. This file follows on from `HYBRID_NOVELTY_PLAN.md`.

## 1. The problem: local gains have not turned into public-LB gains

| Change | Local signal | Public LB |
|---|---|---|
| C: base + own spec2mol_r, leader-safe | holdout MRR 0.73 (NP), 0.91 (timsTOF) | 0.461 vs B 0.465 (**−0.004**) |
| D: same model allowed to move rank 1 | (same) | 0.416 (**−0.049**) |
| v66ag + 3-model ensemble overlay (59395111) | NP-238 +0.033; matched-CV DB+ensemble 0.913 vs DB-only 0.817 | 0.502 vs 0.521 (**−0.019**) |
| v66ag without ICE+GL + ensemble (59457269) | — | 0.498 |
| Pure neural retrieval (59486792) | — | 0.167 |

Every neural overlay so far raised local scores and **lowered** the public LB. A −0.019 is about 2–3 molecules losing rank 1. That is bigger than noise, so this is a real gap between local validation and the hidden test, not bad luck.

**Why the current local panels don't predict the hidden test:**
1. **The truth is always in the pool.** NP-238 and matched-CV score candidates where the answer is guaranteed to be present. The hidden test is limited by recall and has about ⅓ novel molecules. A reranker can't help those, but it can still break correct rank-1 answers.
2. **The pool is wrong.** Our models were judged on our own 268k-structure mass pools. The pipeline ranks PubChem/COCONUT candidates that already carry ICE+GL, prior and library features. A gain over "DB-only features" doesn't mean a gain over v66ag's LightGBM plus ICE+GL. The replay shows that: LightGBM already scores **0.979 MRR (228/236 top-1)** on the NP replay, so the panel is saturated and leaked.
3. **NP-250 leaks.** All 250 molecules have spectra in riken/gnps/mona, so the upstream assets were probably trained on them.
4. **The visible test is not the hidden test.** All **400 visible molecules (1,213 spectra) match enveda-180 exactly**, with a unique label recovered for every one (spectrum key match, checked today). Its instrument and adducts match the hidden test, but its chemistry is drug-like and the exact spectra sit in the library.

## 2. Building a validation that predicts the hidden test

Two parts, which are used together.

### V1. Masked replay panel ("proxy-LB")
- **Queries:** the 400 visible molecules (labelled, timsTOF, test adduct mix) **plus** NP-250 (natural-product chemistry). Report each separately and never pool them.
- **Simulate the three novelty classes per query by masking, chosen by a fixed hash so it is reproducible:**
  - **Class 1, ~25%:** delete only the query's own spectra from the library. Spectra of the same structure from other sources stay.
  - **Class 2, ~45%:** delete **every** spectrum of that InChIKey14 from library, analog and training-lookup paths. The structure stays in PubChem/COCONUT.
  - **Class 3, ~30%:** also delete the structure (and its tautomers) from every candidate database. Only analog or de novo paths can recover it.
- **Run the full v66ag pipeline once** on this masked panel, as a Kaggle run of about 7 h for about 650 molecules (or split it), and **freeze the per-molecule top-60 candidate lists with all features**. After that, every reranker, overlay or fusion experiment replays offline in seconds, the same way `pre_lightgbm_replay` works.
- Our own models that touch the panel are retrained with the panel molecules excluded. Third-party assets can't be retrained. Their leakage is the same in every arm, so **deltas** stay usable even if absolute scores are inflated.

### V2. Calibrate the proxy against LB history before trusting it
Replay past submissions on V1 and check that the proxy reproduces the **sign and rough size** of the large LB moves:

| Must reproduce | LB delta |
|---|---|
| D (rank-1 fusion) is clearly worse than C | −0.045 |
| v66ag + ensemble overlay is worse than v66ag | −0.019 |
| P505 beats B | +0.040 |
| v66ag beats P505 | +0.016 |

- **If all four signs match**, the proxy is trusted for decisions. The rule then is that a change must win on the proxy with a paired-bootstrap 95% CI above 0 and must not lose on any novelty class.
- **If they don't match**, the proxy is still misspecified, for example in the class mix or masking. Fix that before running any model experiment. Every experiment without this check is a public-LB lottery with a ±0.004-per-molecule noise floor.

### Decision rules, from then on
- **Selection uses the proxy only.** Public LB is a once-a-day sanity check, never a tuning target.
- Always report: the class-1/2/3 breakdown, top-1 **rescues vs. breaks** (breaks weigh most, because rank-1 losses cost the most), and visible-400 vs. NP-250 separately.
- Make the final picks by the proxy's **class-weighted** score with class 3 at ≥30%, because novel molecules are thought to sit mostly in the private set.

## 3. The two pasted ideas

**Spectrum-to-atom cross-attention reranker on top-25/60: worth trying, best of the new architecture ideas.**
- A cross-encoder can express "this peak comes from this sugar or OH position", which a pooled bi-encoder cosine can't. Positional isomers are the main error, so it targets the right thing.
- Make peaks attend to **subformula-annotated** peak tokens (MIST-style). Without formula labels, peak-to-atom alignment is much harder to learn.
- Train it on lists that look like inference: same-formula PubChem isomers plus generated regioisomers (the edit-pool from `HYBRID_NOVELTY_PLAN.md` §3), with a listwise loss. There are about 270k labelled molecules, so overfitting isn't the issue that NP-250 would be.
- **The real bar is ICE+GL, not our bi-encoder.** ICE+GL already does explicit peak-to-fragment matching. The question is whether it adds information *beyond ICE+GL features* on the V1 frozen lists. Judge it there.
- Cost: 60 candidates × ~400 molecules = 24k pairs, a few seconds on a T4.

**Graphormer-style all-pair distance bias: fold it into the reranker instead of running it separately.**
- The test median is about 348 Da, roughly 25 heavy atoms with a graph diameter around 10–14. d7 already sees most of the molecule, and d7 only clearly beat d5 above 450 Da (`REGIME_FINDINGS.md` D). The expected gain is mostly on glycosides and large scaffolds.
- GLACIER in the pipeline is already a Graphormer, so a second one partly duplicates it.
- Recommendation: use a shortest-path-biased transformer as the **atom encoder inside the cross-attention reranker**. That is one model and one experiment, with dense attention being cheap at ≤70 atoms.

## 4. Experiments to try, in priority order

Gate means the condition for adopting a result.

| # | Experiment | Why | Gate | Cost |
|---|---|---|---|---|
| **0** | **Build V1 masked proxy + freeze top-60 lists** | Nothing else can be judged without it | — | 1 Kaggle run + 1 day of code |
| **0b** | **Calibrate V2 against LB history** | Shows whether the proxy predicts the LB | 4/4 signs | minutes (replay) |
| 1 | Diagnose why the ensemble overlay lost 0.019: replay 59395111 on V1, list the rank-1 breaks by class/regime | Explains the failure before building more overlays | — | minutes |
| 2 | Fair 3-arm training (FP / Graph / Hybrid) in one trainer | Removes the recipe confound | proxy paired CI > 0 | ~1 h 5090 or ~5 h Kaggle |
| 3 | Overlay as **features** to v66ag's LightGBM instead of post-hoc RRF | Lets the ranker learn when to trust the neural score, which fixes the rank-1 breaks | proxy, breaks ≤ rescues | low |
| 4 | Regime-gated fusion (negative mode, >450 Da, tight ICE+GL margin) | The models are complementary by regime | proxy per regime | low |
| 5 | Masked-truth 1-edit analog completion, measured then trained | Class 3 scores 0 today | class-3 proxy MRR | medium |
| 6 | Tail-slot (18–25) analog injection | Nearly free upside on class 3 | no class-1/2 loss | low |
| 7 | Spectrum-to-atom cross-attention reranker with SPD-biased atom encoder | Isomer discrimination | beats ICE+GL-feature ranker on proxy | high (2–3 days) |
| 8 | 2-edit analogs (beam-capped) | +8% reachability | class-3 proxy | medium |
| 9 | Distill the ensemble into the Hybrid (KL on hard negatives) | Cheaper single model | proxy ≥ blend | medium |
| 10 | Small attention fusion over frozen model scores, trained on enveda-180 holdout lists | Learned stacking | proxy, beats #3 | medium |
| 11 | Negative-mode forward coverage (FIORA-OS, open MSnLib weights only) | 18.6% of spectra under-served | proxy neg-mode | medium |
| 12 | Formate `[M+CH2O2-H]-` handling audit in v66ag | Possible 46 Da bug | unit test | low |
| — | Skip this week: 3-edit analogs, more training spectra, full Noisy Student, NIST (**banned for submissions**) | Low expected value or not allowed | — | — |

**Critical path:** 0 → 0b → 1 → 3 / 2 → 5 → 6. If 0b fails, stop modelling and fix the proxy. The current models already raise local numbers. What has been missing is any evidence that a change helps on the hidden test.
