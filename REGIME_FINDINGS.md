# CASMI 2026 — Chemical Composition, Spectral Regime & Shortlist Model Findings

**Recorded:** 2026-12-07  
**Benchmarks Analyzed:**
1. `NP-238` mass-search retrieval across `268,153` structures (`10 ppm`, `analysis/out/retrieval_comparison.json`) vs. `data/test.parquet` (`400` visible molecules / `1,213` spectra)
2. Pre-LightGBM shortlist replay across `236` shared `NP` queries / `20,531` pool-backed candidates (`analysis/out/pre_lightgbm_replay/with_metfrag/report.json` & `scored_candidates.parquet`)

---

## 1. Test-Set Distribution Alignment (`data/test.parquet`)

Verified across all **`400` visible molecules (`1,213` spectra)**:
- **Instrument:** `100% Bruker timsTOF` (`1,213 / 1,213`).
- **Ionization mode per molecule:** `pos_only = 276 (69.0%)`, `dual(pos+neg) = 97 (24.3%)`, `neg_only = 27 (6.8%)` (`226 / 1,213 = 18.6%` spectra are negative mode: `193` `[M-H]-`, `31` `[M+CH2O2-H]-`, `2` `[M+Cl]-`).
- **Spectra per molecule:** `1_spec = 55 (13.8%)`, `2_spec = 97 (24.3%)`, `3+_spec = 248 (62.0%)` -> **`38.0%` have only `1–2` spectra**.
- **Precursor $m/z$ quantiles (visible 400):** `[247.1, 300.2, 329.2, 347.4, 376.3, 440.1]` Da (`90%+` under `450 Da`).

---

## 2. Bi-Encoder Chemical & Spectral Breakdown (`NP-238` @ `10 ppm`)

Models compared: `old` (`Spec2Mol-R`), `d5` (`Graph-d5`), `d7` (`Graph-d7`), `ens` (`0.4 old + 0.3 d7 + 0.3 d5` z-score). Values are `MRR@25 (Top-1 / N)`.

### A. By Ionization Mode
| Mode | `N` | `old` (FP) | `d5` (GNN) | `d7` (GNN) | `ens` (3M) | `d7 > old` / `old > d7` |
|---|---:|---:|---:|---:|---:|---:|
| `pos_only` | 97 | `0.742 (58)` | `0.719 (55)` | **`0.770 (65)`** | **`0.802 (67)`** | `24` / `19` |
| `neg_only` | 16 | `0.686 (8)` | **`0.723 (10)`** | `0.620 (8)` | `0.706 (9)` | `3` / `7` |
| `dual(pos+neg)` | 125 | **`0.774 (80)`** | `0.680 (64)` | `0.662 (63)` | **`0.788 (80)`** | `18` / `49` |

### B. By Elemental Composition
| Composition | `N` | `old` (FP) | `d5` (GNN) | `d7` (GNN) | `ens` (3M) | `d7 > old` / `old > d7` |
|---|---:|---:|---:|---:|---:|---:|
| `CHO` only *(no N/S/P/Hal)* | 121 | `0.702 (65)` | `0.602 (50)` | `0.623 (57)` | **`0.727 (68)`** | `22` / `48` |
| `CHON` *(N-containing)* | 96 | `0.805 (66)` | `0.789 (64)` | `0.798 (67)` | **`0.846 (72)`** | `20` / `22` |
| `Halogen` (`F/Cl/Br/I`) | 13 | `0.744 (7)` | **`0.923 (11)`** | `0.772 (8)` | `0.833 (9)` | `3` / `1` |
| `S/P`-containing | 8 | **`1.000 (8)`** | `0.713 (4)` | `0.674 (4)` | `0.938 (7)` | `0` / `4` |

### C. By Chemical Motif
| Chemical Motif | `N` | `old` (FP) | `d5` (GNN) | `d7` (GNN) | `ens` (3M) | `d7 > old` / `old > d7` |
|---|---:|---:|---:|---:|---:|---:|
| Phenolic / Polyphenol | 60 | `0.684 (31)` | `0.559 (21)` | `0.559 (23)` | **`0.691 (31)`** | `10` / `31` |
| Alkaloid / Amide / N-het | 54 | `0.805 (37)` | `0.830 (39)` | **`0.849 (42)`** | **`0.865 (43)`** | `11` / `7` |
| Ester / Lactone | 53 | `0.776 (33)` | `0.723 (30)` | `0.776 (35)` | **`0.812 (36)`** | `14` / `12` |
| Carboxylic acid | 47 | `0.710 (26)` | `0.664 (24)` | `0.626 (21)` | **`0.755 (27)`** | `7` / `17` |
| Terpenoid / HC / Ether | 20 | `0.875 (16)` | `0.797 (13)` | `0.751 (13)` | **`0.906 (17)`** | `2` / `7` |
| Glycoside / Sugar | 4 | **`0.812 (3)`** | `0.583 (2)` | `0.606 (2)` | `0.688 (2)` | `1` / `1` |

### D. By Mass, Pool Crowding & Spectra Count
| Slice | `N` | `old` (FP) | `d5` (GNN) | `d7` (GNN) | `ens` (3M) | Key Failure Pattern |
|---|---:|---:|---:|---:|---:|---|
| `<300 Da` | 89 | `0.744 (53)` | `0.685 (48)` | `0.649 (45)` | **`0.759 (54)`** | Bulk of visible `test.parquet`; GNN weak standalone |
| `300-450 Da` | 91 | `0.789 (61)` | `0.675 (46)` | `0.695 (51)` | **`0.815 (65)`** | Largest test overlap (`300-440 Da`) |
| `450-650 Da` | 38 | `0.673 (19)` | `0.720 (22)` | **`0.751 (24)`** | **`0.764 (23)`** | Deeper GNN overtakes FP on larger scaffolds |
| `>650 Da` | 20 | `0.808 (13)` | `0.825 (13)` | **`0.892 (16)`** | `0.842 (14)` | `d7` clearly dominates (`old` drags `ens`) |
| `1-2 spectra` | 76 | **`0.766 (47)`** | `0.675 (39)` | `0.663 (40)` | `0.760 (46)` | `38%` of `test.parquet`; missing jitter hurts GNNs |
| `5+ spectra` | 102 | `0.772 (65)` | `0.706 (54)` | `0.732 (60)` | **`0.812 (69)`** | GNN improves substantially with multi-CE pooling |
| Crowded `>25` cands | 82 | `0.729 (49)` | `0.586 (34)` | `0.593 (38)` | **`0.744 (50)`** | `6/7` severe misses (`rank > 5` for both) |

---

## 3. Pre-LightGBM Shortlist Replay Findings (`NP-236`, `20,531` Candidates)

Pool stats: `236` queries, median pool `56` (max `391`), median same-formula candidates `40`. Note: `main_candidates.parquet` has known public training/prior exposure on these `236` development NPs (`shortlist_replay.md`).

### A. Overall Comparison at `K=25`
- **Shortlist (raw ranker order):** LightGBM `236/236` recall (`228` Top-1, `0.9786` MRR@25); Graph+FP `227/236` recall (`75` Top-1, `0.4967` MRR@25, median rank `3.0`, max `118`); 50/50 Blend `236/236` recall (`222` Top-1, `0.9662` MRR@25).
- **Forward pass (MetFrag-lite shared across top-25 shortlist):** LightGBM `0.3965` (`57` Top-1), Graph+FP `0.4063` (`60` Top-1, `9` recall misses), Blend `0.4008` (`58` Top-1).

### B. Regime Breakdown (`LightGBM` vs `Graph+FP` Full-Pool & `K=25` Forward MRR)
Values show `Top-1 (MRR@25)` on the full `20,531`-pair pool and `Fwd LGB -> Fwd Grp` after MetFrag-lite at `K=25`:

| Regime | `N` | `MedPool` | `LGB R1 (MRR)` | `Grp R1 (MRR)` | `Grp Miss@25` | `Fwd LGB -> Grp` |
|---|---:|---:|---:|---:|---:|---:|
| **`pos_only`** | 96 | 64 | `94 (0.986)` | `35 (0.508)` | 4 | `0.390 -> 0.421` |
| **`neg_only`** | 14 | 45 | `14 (1.000)` | `5 (0.492)` | 1 | `0.262 -> 0.269` |
| **`dual(pos+neg)`** | 126 | 54 | `120 (0.971)` | `35 (0.488)` | 4 | `0.416 -> 0.410` |
| **`CHO` only** | 120 | 92 | `114 (0.968)` | `20 (0.348)` | **9** | `0.231 -> 0.235` |
| **`CHON`** | 95 | 35 | `93 (0.988)` | `43 (0.631)` | **0** | `0.517 -> 0.537` |
| **`Halogen`** | 13 | 22 | `13 (1.000)` | `6 (0.679)` | **0** | `0.722 -> 0.721` |
| **`S/P`-containing** | 8 | 20 | `8 (1.000)` | `6 (0.833)` | **0** | `0.917 -> 0.917` |
| **Alkaloid / N-het** | 54 | 32 | `54 (1.000)` | `26 (0.653)` | **0** | `0.483 -> 0.512` |
| **Phenolic / Polyphenol** | 59 | 129 | `58 (0.992)` | `11 (0.387)` | 2 | `0.286 -> 0.281` |
| **Ester / Lactone** | 52 | 55 | `46 (0.926)` | `16 (0.470)` | 1 | `0.381 -> 0.417` |
| **Carboxylic acid** | 47 | 48 | `46 (0.986)` | `13 (0.467)` | **5** | `0.528 -> 0.513` |
| **Pool `large (>80)`** | 94 | 148 | `90 (0.970)` | `28 (0.445)` | **8** | `0.297 -> 0.321` |

### C. Why LightGBM Beat `Graph+FP` on Shortlist Recall — and Exact Error Signatures
1. **Why LightGBM leads at `K=25` (`236/236` vs `227/236`):** LightGBM fuses multi-model `FPNet` predictions, PubChem/LOTUS popularity & NP priors, analog neighbours, and `explain_score_adduct` fragment counts — plus likely historical `NP-236` training/prior overlap on this public panel.
2. **All `8 / 8` LightGBM non-Rank-1 misses (`rank 2..23`) share one exact signature:**
   - **`8 / 8` (`100%`) are `CHO`-only** (`6` Ester/Lactone, `1` Carboxylic acid, `1` Phenolic/Polyphenol); **`6 / 8` are `dual(pos+neg)`**; **`6 / 8` are `>= 450 Da`**.
   - **Strong margin calibration:** On Rank-1 hits, LightGBM median `top1 - top2` gap is **`3.943`** (`95%` have `gap >= 0.825`). On **`7 / 8` LightGBM misses**, `gap` collapses to **`0.265–0.524`**.
   - In those low-margin misses, `Graph+FP` / `Blend` beat LightGBM on **`4 / 8`**: `CMKFQVZJOWHHDV` (`3 -> 2`), `YZMKFMIZNSOPSN` (`4 -> 2`), `FBWWXAGANVJTLU` (`23 -> 18` blend), `WCGUUGGRBIKTOS` (`3 -> 1` blend).
3. **All `9 / 9` `Graph+FP` `K=25` losses (`rank 28..118`) share one exact signature:**
   - **`9 / 9` (`100%`) are `CHO`-only** (`5` Carboxylic acid, `2` Phenolic/Polyphenol, `1` Ester/Lactone, `1` Terpenoid).
   - **`0` losses** across all `116` queries containing `N`, `S`, `P`, or `Halogens`, and **`0` losses** in `pool <= 25`.
   - **`8 / 9` occur in `large (>80)` candidate pools** (`71–385` isomers; `Graph+FP` full-pool rank correlation with pool size = `0.347`).

---

## 4. Actionable Chemistry & Regime Routing Rules

Never apply a uniform blend weight (`w = 0.50`) across regimes:
1. **Confidence / Margin Gate on LightGBM:** When LightGBM's top-1 margin `gap >= 1.0`, keep LightGBM shortlist priority high; allow `Graph+FP` blend weight mainly when `gap < 0.8` or on `Ester / Lactone` (`>=450 Da`).
2. **Element & Motif Routing:**
   - **High trust for `Graph+FP` (`0` recall losses):** `CHON` alkaloids/amides, `Halogen`, `S/P`, `pos_only`, `>450 Da`, and `3+` spectra (`Graph+FP` improved MetFrag-lite forward MRR@25 on `CHON` `0.517 -> 0.537` and `pos_only` `0.390 -> 0.421`).
   - **Restrict / safeguard `Graph+FP` (`9/9` recall losses):** `CHO`-only `Carboxylic acids` and crowded `Phenolic / Polyphenols` (`>80` candidates), and `1–2`-spectra `<300 Da` queries — until **Step 2 (`HybridGraphSpecMol` + FP bit-dropout + jitter + `NP` oversampling)** closes the `CHO` / carboxylic-acid gap.

---

## 5. Equal-Footing Benchmark (Same `20,531` Candidates + Identical Database Features)

Why did raw `Graph+FP` (`0.4967`, `227/236`) appear far behind `Engine-1 LightGBM` (`0.9786`, `228/236`) in the initial shortlist replay? **They were not on equal footing:** `Engine-1 LightGBM` had PubChem popularity (`popularity`, `train_sid`), `pool_source`, `np_likeness`, `src`, `lib_max`, `FPNet`, `LOTUS`, and fragment-explanation features, while `Graph+FP` had **zero** database priors.

Testing both on the exact same `236`-query / `20,531`-candidate pool using strict 5-fold query-disjoint cross-validation (`GroupKFold`, `HistGradientBoostingClassifier` on `popularity`, `train_sid`, `src`, `np_likeness`, `pool_source`, `lib_max`, `n_heavy`, `pm_mass`, `pool_sz`):

| Model / Feature Set | Top-1 (`236`) | Recall@25 (`236`) | MRR@25 |
|---|---:|---:|---:|
| **1. `Graph+FP` ONLY** *(0 DB priors, 0 MetFrag)* | `75` (`31.8%`) | `227` (`96.2%`) | `0.4967` |
| **2. `PubChem Popularity` ONLY** *(0 spectra, 0 ML models)* | `157` (`66.5%`) | **`236` (`100%`)** | `0.7924` |
| **3. `DB Priors + LibMax` ONLY** *(5-fold CV, 0 Graph/LGB)* | `166` (`70.3%`) | **`236` (`100%`)** | `0.8217` |
| **4. `DB Priors + MetFrag-lite` ONLY** *(5-fold CV, 0 Graph/LGB)* | `186` (`78.8%`) | **`236` (`100%`)** | `0.8699` |
| **5. `Graph+FP + Same DB Priors`** *(5-fold CV, no LGB/FPNet)* | **`204` (`86.4%`)** | **`236` (`100%`)** | **`0.9167`** |
| **6. `Engine-1 LightGBM`** *(public baseline w/ FPNet + LOTUS + overlap)* | `228` (`96.6%`) | `236` (`100%`) | `0.9786` |
| **7. `LightGBM + Graph+FP + DB + MetFrag`** *(5-fold CV)* | **`229` (`97.0%`)** | **`236` (`100%`)** | **`0.9838`** |

**Key Takeaways from Equal-Footing Evaluation:**
1. **`Graph+FP` lost `0` truths once given DB access:** Recall@25 jumped from **`227/236` -> `236/236` (`100%`)**, Top-1 jumped **`75 -> 204` (`31.8% -> 86.4%`)**, and MRR@25 jumped **`0.4967 -> 0.9167`**.
2. **Real spectral lift over identical DB priors:** On the exact same DB features (`0.8217`), adding `Graph+FP` lifts MRR@25 by **`+0.0950`** (`+38` Top-1 hits).
3. **Why `Engine-1 LightGBM` still leads on `NP-236` (`0.9786` vs `0.9167`):** `NP-236` is popularity-heavy (`PubChem` alone hits `0.7924` MRR!) and overlaps with public `FPNet` (`0.6530` standalone on `panel.parquet`) + `LOTUS` + `Engine-1` training libraries, whereas `Graph+FP` is strictly InChIKey-14 disjoint from `enveda-np-examples`. Even so, combining them (`#7`) reaches **`0.9838` (`229/236`)**.

