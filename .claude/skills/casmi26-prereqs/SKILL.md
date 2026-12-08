---
name: casmi26-prereqs
description: Background for the Enveda CASMI 2026 Kaggle competition (MS/MS spectra → SMILES, MRR@25). Covers the rules, data, metric, past CASMI winners, state-of-the-art models, published Kaggle notebooks with their scores, and discussion tips. Load it before planning, building, validating or submitting anything for this competition.
---

# Enveda CASMI 2026: prerequisites

Collected on 2026-11-23. Leaderboard numbers and notebook scores change daily, so re-check them before relying on them.
The published-notebook scores were gathered by a Haiku agent and not independently verified. Scores marked as from write-ups are self-reported.

## 1. The competition
- **URL:** https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- **Host:** Enveda. Featured code competition.
- **Deadlines:** accept the rules and merge teams by **2026-12-07**. Final submission **2026-12-14**, 23:59 UTC.
- **Prizes:** $50k total ($16k, $12k, $9k, $7k, $6k).
- **Task:** predict a molecule's 2D SMILES from its LC-MS/MS spectra. Submit up to 25 ranked guesses per `molecule_id`, joined with `;`. Several spectra (different collision energies or adducts) can belong to one molecule, so aggregate evidence per molecule.
- **Metric:** MRR@25. A guess is correct if its InChIKey first block (InChIKey14) matches the answer, after RDKit tautomer canonicalization (RDKit pinned at 2026.03.3). Stereochemistry and tautomer form don't matter.
- **Submission:** `submission.csv` with columns `molecule_id,smiles`.
  - Rejected if a column is missing, the file is empty, it has nulls, a `molecule_id` repeats, or a molecule has more than 25 guesses.
- **Code rules:** submit from a notebook. CPU or GPU, 9 h maximum, internet off. Freely and publicly available external data and pretrained models are allowed.
- **Test set:**
  - About 1,500 spectra of about 400 molecules, all from a Bruker timsTOF.
  - 1–16 spectra per molecule (median 3). Masses 157–1,159 Da.
  - Ten adducts: [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Na]+, [M+K]+, [M-H]-, [M-H2O-H]-, [M+CH2O2-H]-, [M+Cl]-.
  - Public/private split is 31% / 69%. The public board is about 130 molecules, and one molecule moving rank 2 → 1 is worth about 0.004–0.008.
  - The visible `test.parquet` is made of training examples. The hidden one replaces it at rerun.
- **Novelty classes (the mix is hidden):**
  1. Has public library spectra
  2. In PubChem or COCONUT but has no public spectra
  3. Novel (not in PubChem), so needs de novo generation
- **Training data:** `train.parquet`, about 2.5M spectra of about 275k structures. Label columns: `normalized_smiles`, `inchikey14`, `molecular_formula`. Also `ingest_lib` and `precursor_error_ppm` (a label-quality signal).
  - **enveda-180:** 1.15M spectra on the same timsTOF as test, but drug-like chemistry.
  - **enveda-np-examples:** 250 natural products put through the test pipeline. The closest match to test.
  - **Others:** pluskal_ms2/MSnLib (Orbitrap, NCE), riken, gnps, massbank, mona, spectraverse, msdial, drug_plus, masaryk.
  - For collision energy, use `collision_energy_ev`. It is the column aligned with test.
- **Leaderboard on 2026-11-23:** #1 0.552, #10 0.520, #20 about 0.511. 5,784 teams.

## 2. Host rulings on external data (discussions 750330, 748270)
- **NIST is banned**, including any model trained on it. This rules out some ICEBERG, SCARF and MIST-CF variants and Spec2Mol.
- **Allowed:** MassSpecGym, ICEBERG/GLACIER, DreaMS, CFM-ID 4, PubChem, COCONUT, ChEBI, LIPID MAPS, newer GNPS/MassBank releases, and Enveda-180 from Zenodo. Data licensed non-commercial-only (CC-BY-NC) is OK.
- **Pretrained checkpoints** are allowed only if their training code and data are public and the results can be reproduced.
- **CSI:FingerID** structure search is an online service, so it can't run in an offline notebook. Reimplement the method instead.

## 3. Past CASMI lessons (2012–2022; academic contests, different scoring)
| Year | Winner (method) | What made the difference |
|---|---|---|
| 2012 | Oberacher (multi-library search) | Library search is unbeatable when the compound is in a library |
| 2013 | Newsome & Nikolic (manual) | ChemSpider, SciFinder, Reaxys |
| 2014 | Ridder (MAGMa, formula); Allen (CFM-ID plus a database score, structure) | HMDB first; PubChem filtered by citation counts; bonus for curated-database membership |
| 2016 | Nikolic (manual NP); Brouard CSI:IOKR (spectra only); Kind MS-FINDER plus metadata (76%) | Citation counts alone gave 143 of 208 at rank 1; combining methods won |
| 2017 | Jena SIRIUS + CSI:FingerID (categories 1, 2, 4); Kind (category 3) | Fragmentation trees and fingerprint prediction; wrong formulas sank answers |
| 2022 | No official winner. Best automated was Jena at 26–29% correct structures | Formulas above 90% correct; the deep-learning entry got about 1% |

**Lessons that carry over:**
- Search libraries first.
- A "how common or natural is this molecule" prior and the choice of candidate database matter a lot. COCONUT is the key database for natural products.
- Fingerprint prediction beats classic fragmentation tools.
- Ensembles of different scorers win.
- Get the formula and adduct right first.
- Overlap between training and test structures inflates validation scores.

## 4. State-of-the-art models (MassSpecGym benchmark unless noted)
- **JESTR:** contrastive molecule–spectrum embedding. Retrieval leader at 15.1% top-1 and 60% top-20.
- **MIST:** formula-annotated peak transformer that predicts a fingerprint from the spectrum. 14.6% top-1 retrieval. Its encoder is reused by most de novo models. Trained on NPLIB1.
- **DiffMS:** MIST encoder plus a graph-diffusion decoder constrained by the formula. The decoder is pretrained on 2.8M molecules (COCONUT, HMDB, DSSTox, MOSES). 8.3% top-1 de novo on NPLIB1.
- **MIST+MolForge:** claims 28% top-1 de novo (preprint, unverified).
- **MSNovelist:** fingerprint plus formula, decoded to SMILES by an RNN. About 25% top-1.
- **DreaMS:** self-supervised foundation model with open weights, from Pluskal lab.
- **ICEBERG / SCARF:** simulate spectra from candidate structures for retrieval. Check that the weights you use weren't trained on NIST.
- **MS2Mol:** Enveda's own seq2seq de novo model. 21% close match on 226 undiscovered natural products.

## 5. Published Kaggle notebooks (as of 2026-11-23)
| Public score | Notebook | What it adds |
|---|---|---|
| 0.508 (best version) | heliosli/public-inference-pipeline-v4-final | 0.465 base, plus a rank-1 fragment check, FRIGID formula-constrained generation, and an isomer reranker on rank 1 |
| 0.505 | kozykappa/casmi26-lb-0-505 | Second neural model, fragment check, reranker |
| 0.505 | ozertuu/0-498-casmi26-dual-neural-physical-isomer | Two neural models, natural-product priors, extra external spectral library (APEX), timsTOF mass-accuracy prior |
| 0.501–0.505 | goodpjw2008, jnliang, jiyuhao1213, flexonafft, koushikrudra | Forks of one stack |
| 0.500 | omerfarukmerey/casmi26-0-500-aprior-stack-fr-after-p5-tail | APRIOR and UNIQ added to the 0.495 notebook |
| 0.495 | taeyangg4/casmi26-lb-0-495-network-fr-p5-tail | Reranking by neighbouring test molecules, plus FRNet fragment rerank on ranks 3–25 |
| 0.487 | prvsiyan/analog-propagation-casmi-2026-baseline | Analog propagation, neural scorer, leader-safe consensus |
| 0.465 | sanpier/pubchem-neural025-lb-0-466, dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures | Shared base. The dmitriigluzdov notebook is the best guide to the data sources |
| 0.344 | haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline | First strong baseline (see 0.34 below) |
| — | inversion/casmi-denovo-tutorial-notebook | Pinned tutorial. Start here |

**How the scores climbed:**
- **0.06–0.12:** plain library search.
- **0.34:** library match + mass-shifted analog propagation + substructure heuristics + a spectrum-to-fingerprint transformer (about +0.08 on its own), combined by a gradient-boosted ranker.
- **0.42:** forward-simulator rescoring (ICEBERG/GLACIER) and PubChem as an extra candidate source.
- **0.465:** neural rank fusion plus a "leader-safe" rule. Keep the base pipeline's rank 1 and let the neural model reorder only ranks 2–25.
- **0.487–0.495:** analog and neighbour reranking, fragment-based reranking.
- **0.500–0.508:** small priors and tie-breakers:
  - **APRIOR:** a prior on which adducts a molecule shows up as
  - **UNIQ:** don't give the same top-1 structure to two different molecules
  - **E180X / NPX:** demote synthetic-looking compounds, boost natural-product-like ones
  - **Isomer reranker:** chooses between same-formula isomers at rank 1

Gains past 0.495 are mostly within noise. The roughly 0.04 between public notebooks and the leaderboard top is held privately.

## 6. Discussion tips
- **Leak (745715):** some forks use the visible `test.parquet` molecule IDs to force rank 1. That breaks at rerun, so avoid those forks.
- **Validation (748524):**
  - Hold out structures: the 250 enveda-np-examples, plus natural products not in COCONUT.
  - Simulate classes 1–3 by removing spectra or neighbours from the candidate pool.
  - Bootstrap over structures and average several seeds. Seed noise is ±0.007–0.02.
  - Random held-out training structures ranked approaches wrongly.
- **No validation in the top lineage (748068):** many 0.43+ notebooks were tuned on the public board only.
- **Isomers (743254):** about 98% of wrong top-1 answers have the correct formula, so isomer ranking is the bottleneck.
  - Deduplicate candidates on InChIKey14 after tautomer canonicalization.
  - ChEBI, LIPID MAPS and NPAtlas add no coverage beyond PubChem plus COCONUT.
  - Database-membership flags looked good on holdouts but hurt the leaderboard.
- **Estimated test mix (unofficial):** about 10–28% library matches, 20–55% known structures, 30–52% novel. An unconfirmed theory says the novel molecules sit mostly in the private set, so de novo strength may decide the final ranking.
- **Mass window:** barely matters on timsTOF, since 99% of spectra are within about 5 ppm.
- **Forking:** pin the Docker image. An unpinned fork lost 0.037. Forks can also silently lose private datasets.

## 7. Code and references
- https://github.com/cubres/enveda-casmi-2026: training scripts for the prvsiyan line (Apache-2.0)
- https://raw.githubusercontent.com/shiferaxa/casmi26/main/docs/plan.md: dated log of what each change scored
- MassSpecGym: https://github.com/pluskal-lab/MassSpecGym
- ICEBERG/SCARF: https://github.com/samgoldman97/ms-pred
- CASMI 2016 paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104
- CASMI 2022 results: https://fiehnlab.ucdavis.edu/resources/casmi

## 8. Setup notes
- The Kaggle CLI is in the `ml` conda env and is logged in (checked 2026-11-23).
- Files: `train.parquet` (3.0 GB), `test.parquet` (4.8 MB), `sample_submission.csv`.
- Downloaded and unzipped into `data/` on 2026-11-23:
  - train: 2,539,608 spectra, 18 columns
  - visible test: 1,213 spectra of 400 molecules, 12 columns
- To re-download: `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data`
- Kaggle pages are rendered with JavaScript, so plain web fetches come back empty. Use `chrome-devtools-axi` to read them.

## 9. Suggested plan
1. Start from the 0.465 base or prvsiyan's 0.487 notebook.
2. Build the held-out validation from 748524 before tuning anything.
3. Spend the effort on isomer ranking at rank 1 and on de novo candidates for novel molecules (MIST/DiffMS-style, no NIST). Use them to fill leftover slots in the 25 guesses.

## 10. Possible models (options only)
This is a menu of options, not a recommendation. None is required, and none is ranked above the others. Any can be used alone, combined with others, or replaced by something not listed. The hardware notes describe what was measured on 2026-11-23 and are not limits.

**Spectral matching (no training or light training)**
- Cosine, modified cosine, or spectral entropy similarity against the training library
- Learned spectral similarity: Spec2Vec, MS2DeepScore, DreaMS embeddings
- Analog search: neutral-loss or mass-shifted matching to find close relatives

**Spectrum → fingerprint or embedding, used to score candidates**
- MLP or 1D CNN on binned spectra
- Peak-set transformer (MIST-style, optionally with formula-annotated peaks)
- Contrastive spectrum–molecule embedding (JESTR-style; CLIP-like dual encoder)
- Fine-tuned pretrained spectrum encoder (DreaMS or similar)
- Kernel methods (CSI:FingerID / IOKR-style)
- Graph neural network on the candidate molecule, paired with a spectrum encoder

**Forward simulation (predict a spectrum from a candidate, then compare)**
- CFM-ID 4
- ICEBERG / SCARF / MARASON / FraGNNet (check whether the weights were trained on NIST)
- Rule-based fragmentation: MetFrag-style bond breaks, fragmentation trees

**Formula and adduct**
- Isotope- and mass-based formula enumeration (SIRIUS-style)
- Learned formula ranker (MIST-CF-style)

**De novo structure generation**
- SMILES or SELFIES sequence models (MSNovelist, Spec2Mol, MS2Mol, BART/T5-style)
- Graph diffusion constrained by the formula (DiffMS-style)
- Scaffold retrieval followed by generation (MADGEN-style)
- Fingerprint-to-molecule decoders (MolForge-style)
- Fragment or scaffold assembly, or editing nearby library analogs

**Ranking and combining signals**
- Gradient-boosted rankers: LightGBM / XGBoost / CatBoost (LambdaRank or pairwise)
- Logistic regression or a small MLP over candidate features
- Rank fusion: reciprocal-rank fusion, z-score blending, weighted voting
- Specialised rerankers: isomer discrimination, natural-product-likeness, adduct priors

**Priors and auxiliary models**
- Natural-product-likeness scorers (NP-Score, NP Classifier, models trained on COCONUT vs synthetic compounds)
- Compound-class predictors (CANOPUS-style)
- Retention-order or collision-energy-aware features, where available

**Hardware notes (M1, 16 GB, 8-core GPU over MPS)**
- **Light on the M1:** spectral matching, gradient-boosted rankers, small MLP/CNN models, and rule-based methods.
- **Slower on the M1:** transformer encoders, contrastive models, and pretrained-encoder fine-tuning. Kaggle GPUs (30 free hours a week) or a rented GPU help here (RTX 4090 about $0.13–0.89/h as of Nov 2026).
- **Heavy, needs a rented or Kaggle GPU:** training forward simulators or de novo generators from scratch.
