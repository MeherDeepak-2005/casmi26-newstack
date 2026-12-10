#!/usr/bin/env python3
"""Build report/CASMI26_architectures_experiments.pdf: architecture diagrams + every experiment and score.
  python report/build_report.py
"""
import subprocess
from pathlib import Path

import diagrams as D

HERE = Path(__file__).resolve().parent
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'


def table(head, rows, cls=''):
    h = ''.join(f'<th>{c}</th>' for c in head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def fig(svg, n, cap, page=True):
    return (f'<figure class="fig{" page" if page else ""}">{svg}<figcaption><b>Figure {n}.</b> {cap}</figcaption></figure>')


CSS = """
@page { size: A4; margin: 15mm 14mm 16mm 14mm; }
body { font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; font-size: 9.6pt; color: #1a1a1a; line-height: 1.42; }
h1 { font-size: 22pt; margin: 0 0 4px 0; letter-spacing: -0.3px; }
h2 { font-size: 14pt; border-bottom: 2px solid #222; padding-bottom: 3px; margin: 20px 0 8px; break-after: avoid; }
h3 { font-size: 11pt; margin: 14px 0 5px; break-after: avoid; }
p { margin: 5px 0; }
.sub { color: #555; font-size: 10.5pt; margin-bottom: 14px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 8.8pt; break-inside: avoid; }
th { background: #f0f0f0; text-align: left; border-bottom: 1.5px solid #333; padding: 4px 6px; font-weight: 600; }
td { border-bottom: 1px solid #e2e2e2; padding: 3.5px 6px; vertical-align: top; }
td.num, .numt td:not(:first-child) { font-variant-numeric: tabular-nums; }
.box { border: 1.5px solid #6c8ebf; background: #f3f7fc; border-radius: 6px; padding: 8px 12px; margin: 8px 0; break-inside: avoid; }
.warn { border-color: #b85450; background: #fcf3f2; }
.good { border-color: #82b366; background: #f3f9f1; }
.fig { margin: 8px 0; text-align: center; break-inside: avoid; }
.fig.page { break-before: auto; }
.fig svg { width: 100%; height: auto; max-height: 200mm; }
figcaption { font-size: 8.8pt; color: #333; text-align: left; margin-top: 6px; }
.legend span { display: inline-block; padding: 1px 8px; border-radius: 4px; margin-right: 6px; font-size: 8.5pt; font-weight: 600; border: 1.3px solid; }
code { font-family: Menlo, monospace; font-size: 8.4pt; background: #f4f4f4; padding: 0 3px; border-radius: 3px; }
ul { margin: 4px 0 6px 18px; padding: 0; } li { margin: 2px 0; }
.small { font-size: 8.5pt; color: #444; }
.neg { color: #b03a2e; font-weight: 600; } .pos { color: #2e7d32; font-weight: 600; }
"""

LEGEND = ('<p class="legend">'
          '<span style="background:#d5e8d4;border-color:#82b366">Norm</span>'
          '<span style="background:#fff2cc;border-color:#d6b656">Feed-forward / scorer</span>'
          '<span style="background:#dae8fc;border-color:#6c8ebf">Attention / similarity</span>'
          '<span style="background:#f8cecc;border-color:#b85450">Masked attention / conditioning / failed probe</span>'
          '<span style="background:#e1d5e7;border-color:#9673a6">Graph / edit chemistry</span>'
          '<span style="background:#ffe6cc;border-color:#d79b00">Output heads</span></p>')

N, P = '<span class="neg">', '</span>'
G = '<span class="pos">'


def build():
    lb = D.bar_chart([
        ('Public 0.531 notebook (not ours)', 0.531),
        ('v66ag reproduction (ours)', 0.521),
        ('P505 reproduction', 0.505),
        ('P505 + FRIGID rank-2 insert', 0.504),
        ('v66ag + 3-model neural ensemble', 0.502),
        ('Base, overlay off (B)', 0.465),
        ('Base + our spec2mol_r v1 (C)', 0.461),
        ('Base + upstream overlay (A)', 0.458),
        ('spec2mol_r allowed to move rank 1 (D)', 0.416),
    ], 'Public leaderboard scores (MRR@25, ~130 public molecules; 1 molecule ≈ 0.004–0.008)',
        hl={'v66ag reproduction (ours)'})

    h = []
    h.append('<h1>CASMI 2026: architectures, experiments and scores</h1>')
    h.append('<div class="sub">MS/MS spectra → molecular structure (MRR@25 over InChIKey-14). '
             'Status on 10 Dec 2026; final submission deadline 14 Dec 2026.</div>')
    h.append('<div class="box"><b>Summary</b><ul>'
             '<li><b>Best public score of ours: 0.521</b> (v66ag reproduction). Best public notebook: 0.531. '
             'Earlier reproductions: P505 0.505, P505+FRIGID 0.504.</li>'
             '<li>Every neural model we trained matched or <b>lowered</b> the public score when added to the pipeline: '
             'rank-1 fusion −0.049, 3-model ensemble −0.019, our spec2mol_r −0.004.</li>'
             '<li>The bottleneck is <b>isomer arbitration at rank 1</b>: 82% of our wrong top-1 answers on the 250 '
             'natural-product examples have the correct formula.</li>'
             '<li>On masked novel (class-3) molecules a model-free analog generator beats every neural scorer '
             '(MRR 0.499 vs 0.259), and 1-edit generation reaches MRR 0.450 with 64 parents. Its gains '
             '<b>vanish in the full replay</b>: v66ag already finds most of those truths.</li>'
             '<li>Natural-product data is saturated: all public real NP spectra add only <b>+67</b> NP structures.</li>'
             '</ul></div>')

    # 1 task
    h.append('<h2>1. Task, metric and data</h2>')
    h.append(table(['Item', 'Detail'], [
        ['Input', '1–16 Bruker timsTOF MS/MS spectra per molecule (median 3), 10 adducts, masses 157–1,159 Da'],
        ['Output', 'Up to 25 ranked SMILES per molecule'],
        ['Metric', 'MRR@25; a hit is an InChIKey-14 match after RDKit 2026.03.3 tautomer canonicalisation'],
        ['Hidden test', '~400 molecules; public/private 31% / 69%; novelty classes 1 (library spectra), '
                        '2 (in PubChem/COCONUT, no spectra), 3 (novel)'],
        ['Training data', '2.54 M spectra of 275,810 structures; enveda-180 (1.15 M timsTOF, drug-like); '
                          '250 natural-product examples through the test pipeline'],
        ['Rules', 'Notebook only, 9 h, offline. <b>NIST data and NIST-trained models are banned.</b>'],
    ]))

    # 2 evaluation
    h.append('<h2>2. Evaluation protocol</h2>')
    h.append('<p>Local gains repeatedly lowered the public board, so every claim below is measured on frozen, '
             'masked proxy panels with the truth hidden from the library, and with paired bootstrap intervals '
             '(5,000 resamples over molecules).</p>')
    h.append(table(['Panel', 'Source', 'Class 1', 'Class 2', 'Class 3', 'v66ag mix score'], [
        ['vis400', 'Visible test (labelled through exact enveda-180 matches)', '2', '276', '122', '0.627'],
        ['np250', '250 natural-product examples', '76', '85', '89', '0.850'],
    ], 'numt'))
    h.append('<ul><li><b>Mix score</b> = 0.25·class 1 + 0.45·class 2 + 0.30·class 3 (the guessed hidden mix).</li>'
             '<li><b>Class-3 rule:</b> a v66ag hit counts only if v66ag\'s own analog channel generated it; '
             'our generated candidates always count, because their truth is hidden from our library.</li>'
             '<li><b>Pre-registered split:</b> sha256(\'fragdiff-v1|id\') mod 2. Split A tunes, split B is touched '
             'once.</li>'
             '<li><b>Leakage caveats:</b> 71% of NP queries keep a training neighbour at Tanimoto ≥ 0.7, so np250 '
             'class 3 (0.705) is optimistic. vis400 class 3 is close to zero (0.053).</li></ul>')
    h.append(table(['v66ag on proxies', 'Class 1', 'Class 2', 'Class 3', 'Raw MRR', 'Mix'], [
        ['vis400', '1.000', '0.803', '0.053', '0.575', '0.627'],
        ['np250', '0.966', '0.882', '0.705', '0.844', '0.850'],
    ], 'numt'))

    # 3 pipeline
    h.append('<h2>3. Production pipeline and leaderboard history</h2>')
    h.append('<p>All competitive public notebooks share one engine (Figure 1). Candidates come from library search, '
             'a formula pool and a rule-edit analog channel. Four LightGBM scorers feed an Engine-1 ranker, '
             'then ICE + GLACIER forward simulation reranks. Neural overlays may only reorder ranks 2–25; '
             'nothing may be wired after cell 42.</p>')
    h.append(LEGEND)
    h.append(lb)
    h.append(table(['Run', 'Change', 'Public LB', 'Δ'], [
        ['B', 'Base pipeline (0.465 lineage), neural overlay off', '0.465', '—'],
        ['A', 'B + upstream overlay', '0.458', f'{N}−0.007{P}'],
        ['C', 'B + our spec2mol_r v1, leader-safe', '0.461', f'{N}−0.004{P}'],
        ['D', 'spec2mol_r RRF on all ranks (rank 1 can change)', '0.416', f'{N}−0.049{P}'],
        ['P505', 'Reproduction of kozykappa 0.505', '0.505', '—'],
        ['P505F', 'P505 + FRIGID #1 inserted at rank 2 (sim ≥ 0.7, ≤ 30 heavy atoms)', '0.504', f'{N}−0.001{P}'],
        ['v66ag', 'Reproduction of the v66ag lineage', '<b>0.521</b>', '—'],
        ['v66ag+3', 'v66ag + 3-model neural ensemble', '0.502', f'{N}−0.019{P}'],
    ], 'numt'))
    h.append(fig(D.fig_pipeline(), 1, 'The production pipeline (left) and where we inserted our own components '
                 '(right, dashed). Red: measured to hurt or fail its gate. Grey: neutral. Purple: this week\'s '
                 'edit-generation work.'))

    # 4 neural retrieval
    h.append('<h2>4. Neural retrieval models</h2>')
    h.append('<h3>4.1 Spec2Mol-R (our retrain)</h3>')
    h.append('<p>Dual encoder: a 4-layer pre-LN transformer over peaks and an MLP over Morgan r2 + MACCS bits '
             '(6.88 M parameters, Figure 2). Trained on Kaggle T4; plateaued after ~1.5 h of a 7 h run.</p>')
    h.append(table(['Measurement', 'Score'], [
        ['Held-out NP examples (250): MRR / top-1', '0.705 / 55%'],
        ['Wrong top-1 answers that are same-formula isomers', '82%'],
        ['Diagnostic MRR, 128 candidates: NP / timsTOF', '0.73 / 0.91'],
        ['Masked 1-edit analogs (NP-238), blind / z-balanced', '0.260 / 0.291'],
        ['Public LB as leader-safe overlay (C) / rank-1 fusion (D)', '0.461 / 0.416'],
    ], 'numt'))
    h.append(fig(D.fig_spec2mol(), 2, 'Spec2Mol-R. Left: spectrum encoder (width 256, 4 layers) with an embedding '
                 'head and a fingerprint head. Right: fingerprint MLP tower. The score feeds a leader-safe '
                 'reciprocal-rank fusion that never touches rank 1.'))
    h.append('<h3>4.2 Hybrid v1 (graph + fingerprint)</h3>')
    h.append('<p>Spectrum transformer with a pairwise m/z-difference attention bias, plus a molecule tower that '
             'combines a 7-hop bond message-passing GNN, a fingerprint MLP and 24 descriptors (8.33 M parameters, '
             'Figure 3). Trained on a RunPod 4090 ($0.98).</p>')
    h.append(table(['Model', 'Stop / audit MRR', 'NP-238 (stop split)', 'Masked 1-edit blind MRR'], [
        ['hybrid_base', '0.531 / 0.669', '0.235', '0.080'],
        ['hybrid_np', '0.576 / 0.701', '0.298', '0.086'],
        ['hybrid_analog', '0.628 / 0.745', '0.376', '0.089'],
        ['Spec2Mol-R (reference)', '—', '—', '<b>0.260</b>'],
    ], 'numt'))
    h.append('<div class="box warn"><b>Why it failed (diagnosis):</b> the embedding collapsed to 15–20 effective '
             'dimensions out of 256. The truth\'s cosine to its nearest sibling is 0.997–0.999. After the /0.1 '
             'temperature the embedding term varies 55–71× more than the fingerprint term, and 90–95% of that '
             'variance comes from the graph branch. The descriptors are constant inside a mass-matched list '
             '(16 of 24 have VIF &gt; 10, ~9 effective dimensions).</div>')
    h.append(fig(D.fig_hybrid_v1(), 3, 'Hybrid v1. The score adds an embedding dot product (temperature 0.1) to a '
                 'fingerprint agreement term; the red box records the measured collapse.'))
    h.append('<h3>4.3 HybridV2 (partitioned retriever)</h3>')
    h.append('<p>Redesign aimed at the collapse (Figure 4): descriptors removed; a 4-layer GNN (later GraphGPS with '
             'random-walk and shortest-path encodings); FiLM conditioning on (adduct, CE) with UNKNOWN tokens; '
             'orthogonal embedding slices e1 (global, may use the fingerprint), e2 (sibling residual) and e3 '
             '(fragmentation physics, GNN only); a peak-query decoder; a listwise loss over 31 same-formula '
             'siblings. Size M = 6.04 M parameters.</p>')
    h.append(table(['Run (20k steps, 4090, $2.42 total)', 'Best V2 calibrated', 'Sibling-pool V3',
                    'Diag blind / oracle', 'e2 participation ratio'], [
        ['A1 base', '0.745 @ 15k', '0.544', '0.161 / 0.349', '21'],
        ['A2 + L_peak', '0.745 @ 20k', '0.555', '0.223 / 0.400', '22'],
        ['A3 + L_KoLeo', '0.739 @ 20k', '0.551', '0.188 / 0.376', '43'],
        ['Old Spec2Mol-R on diag pools', '—', '—', '<b>0.229 / 0.397</b>', '—'],
    ], 'numt'))
    h.append('<ul><li>Sibling cosine at initialisation was already 0.9998 (common-mode collapse). BN + max pool + ZCA '
             'whitening could not push positional isomers below 0.98: an initialisation-scale limit, '
             'not a bug.</li>'
             '<li>GraphGPS: 0.365 s/step (vs 0.08), 14.2 GiB peak; V3 calibrated 0.309 vs random 0.291.</li>'
             f'<li>A2 replayed as the overlay on the proxy lists: np250 {N}−0.009{P} versus the old spec2mol_r '
             '(interval below zero). Kernel built, commit cancelled, <b>not submitted</b>.</li></ul>')
    h.append('<div class="box"><b>Why decorrelating inputs cannot help on its own.</b> For any invertible linear '
             'map A of the inputs, a first layer W·x equals (W·A⁻¹)·(A·x): the network absorbs the transform, so '
             'decorrelated inputs carry no new information. And for a Lipschitz scorer, '
             '|f(x₁) − f(x₂)| ≤ L·‖x₁ − x₂‖: near-identical isomer inputs must get near-identical scores unless '
             'the representation itself separates the edit site.</div>')
    h.append(fig(D.fig_hybrid_v2(), 4, 'HybridV2. Left: spectrum encoder producing z1, z2 and 3,176 fingerprint logits '
                 '(frozen bit mask). Right: GraphGPS molecule tower (local bond message passing, global attention '
                 'with shortest-path bias, SwiGLU), JK pooling with whitening, then FiLM and three embedding slices. '
                 'Top: the training loss.'))

    # 5 rank-1
    h.append('<h2>5. Rank-1 arbitration (FragX cross-encoder)</h2>')
    h.append('<p>Swapping the leader with the runner-up gains +0.5 MRR if the challenger is right and loses 0.5 if '
             'the leader is right. On the proxy lists the leader is right about 7.6 times as often, so a swap '
             'needs a likelihood ratio above ~7.6. Perfect arbitration of ranks 1–2 would be worth only '
             '+0.03 to +0.05.</p>')
    h.append(table(['Scorer', 'Split A AUC', 'Split B AUC', 'np250 / vis400 AUC', 'Split-B top-10 swaps'], [
        ['FragX cross-encoder', '0.83', '0.705 (CI 0.61–0.79)', '0.63 / 0.86', '3 right / 7 wrong'],
        ['Differential-fragment rule', '0.80', '0.65', '0.52 (np B)', '—'],
    ], 'numt'))
    h.append('<p>FragX reached MRR 0.835 and top-1 74% on held-out isomer lists (random 0.39), but failed the '
             'split-B gate. The likely reason: the remaining rank-1 errors come after ICE + GLACIER, which already '
             'used the fragment evidence. Verdict: not wired.</p>')
    h.append(fig(D.fig_fragx(), 5, 'FragX. Fragment tokens from 1–2 bond breaks form the memory (with a learned NULL '
                 'token). Peaks self-attend, then cross-attend to fragments with a per-head bias from ppm mass '
                 'matches and hydrogen shifts. Pooled states give one score per isomer; trained with listwise '
                 'cross-entropy over 8 same-formula candidates.'))

    # 6 analog generation
    h.append('<h2>6. Model-free analog channel and edit generation</h2>')
    h.append('<p>For novel (class-3) molecules: find library <b>parents</b> whose mass is one or two rule edits away, '
             'rank them by modified cosine, apply 46 biotransformation rules, and score each analog by how well '
             'its fragment ions explain the query peaks, with extra weight on peaks the parent spectrum shows '
             'shifted or unshifted (Figure 6).</p>')
    h.append(table(['Experiment', 'Result'], [
        ['Site localizer vs Spec2Mol-R, masked NP-238', f'MRR {G}0.499{P} (top-1 101) vs 0.259 (top-1 36)'],
        ['LightGBM top-5 reranker', 'np250 +0.003 (+4/−3), vis400 +0.024'],
        ['Inject our top-3 before ICE/GL at rank 2', f'np250 {N}−0.008{P} [−0.015, −0.004], vis400 '
                                                     f'{N}−0.024{P} [−0.031, −0.017]'],
        ['Inject at rank 6 / 11', 'np250 0.000, vis400 −0.002 / np250 0.000'],
    ]))
    h.append('<h3>6.1 Reach ceiling: is any library structure within k rule edits of the hidden truth?</h3>')
    h.append(table(['Edits k', 'np250', 'vis400'], [
        ['≤ 1', '78%', '11%'], ['≤ 2', '84%', '19%'], ['≤ 3', '86.8%', '20.1%'], ['≤ 4', '87.2%', '21.5%'],
    ], 'numt'))
    h.append('<p>Going from 2 to 4 edits adds at most 3.6 points of reach on natural products, while the candidate '
             'pool multiplies with each step (median ~2,600 at depth 2 around a truth). Depth is not the '
             'bottleneck.</p>')
    h.append('<h3>6.2 Generation benchmark (masked np250, all panel identities hidden)</h3>')
    h.append(table(['Generator (16 parents)', 'Truth generated', 'Median pool', 'MRR@25', 'Top-1', 'In top 25'], [
        ['1 rule edit', '54.8%', '10', '0.386', '32.8%', '52.8%'],
        ['2 rule edits', '66.0%', '91', '0.373', '32.0%', '56.8%'],
        ['1 edit, site + FragX rerank', '54.8%', '10', '0.367', '30.0%', '53.2%'],
        ['2 edits, site + FragX rerank', '66.0%', '91', '0.340', '27.2%', '56.8%'],
    ], 'numt'))
    h.append('<h3>6.3 Parent retrieval</h3>')
    h.append('<p>A dataset of 5.36 M candidate parents (650 queries) was labelled by whether two rule edits of the '
             'parent regenerate the truth. A LightGBM ranker over 17 truth-blind features (cosine, matched and '
             'shifted peaks, neutral-loss cosine, edit-path counts, consensus Tanimoto to the top-5 parents, …) '
             'was cross-fitted on the pre-registered split.</p>')
    h.append(table(['Share of np250 queries with a reaching parent in top N', 'N=1', 'N=4', 'N=16', 'N=32', 'N=64'], [
        ['Modified cosine', '0.288', '0.508', '0.648', '0.692', '0.736'],
        ['LightGBM parent ranker', '0.300', '0.524', '0.668', '0.724', '0.752'],
    ], 'numt'))
    h.append(table(['End-to-end (1 edit)', 'MRR@25', 'Δ vs 16 cosine', '95% CI', 'Recall'], [
        ['16 cosine parents', '0.386', '—', '—', '54.8%'],
        ['32 cosine parents (current kernel)', '0.429', '+0.042', '[+0.017, +0.069]', '60.8%'],
        ['64 cosine parents', '0.450', '+0.064', '[+0.030, +0.100]', '66.4%'],
        ['64 LightGBM parents', '<b>0.460</b>', '+0.074', '[+0.035, +0.115]', '67.2%'],
    ], 'numt'))
    h.append('<p class="small">Against the deployed 32 parents, 64 adds +0.022 [−0.007, +0.051]; the learned ranker '
             'adds +0.010 [−0.025, +0.045] over cosine at 64. Two-edit generation never beat one edit at the same '
             'parent count.</p>')
    h.append('<h3>6.4 Full proxy replay (insertion into the v66ag lists)</h3>')
    h.append(table(['Setting', 'np250 mix', 'vis400 mix', 'Class-3 truths only we find'], [
        ['v66ag alone', '0.850', '0.627', '—'],
        ['32 parents, tail insert', '0.850', '0.627', '8 / 8'],
        ['64 parents, tail insert', '0.850', '0.627', '8 / 8'],
        ['64 parents, our top-1 at slot 4', '0.8504', f'{N}0.6254{P}', '—'],
        ['64 parents, our top-1 at slot 2', f'{N}0.8430{P}', f'{N}0.6164{P}', '—'],
    ], 'numt'))
    h.append('<div class="box warn"><b>Verdict:</b> generation now produces the right molecule often, but each '
             'insertion pushes down a correct v66ag answer on a class-1/2 molecule about as often as it rescues a '
             'class-3 truth. The missing piece is a reliable signal that v66ag\'s whole list is wrong.</div>')
    h.append(fig(D.fig_sitegen(), 6, 'Model-free analog channel. Left: parent retrieval, rule edits and the site '
                 'score. Right: alternatives we measured at each stage.'))

    # 7 LM
    h.append('<h2>7. Constrained generative SMILES model (in progress)</h2>')
    h.append('<p>A decoder-only transformer (6 layers, width 256, 8 heads, context 160) trained on 406k SMILES from '
             'LOTUS natural products and the library, with every panel identity removed (Figure 7). It proposes '
             'edits outside the 46 hand-written rules: keep a randomly rooted prefix of the parent\'s SMILES, '
             'sample the rest, and keep products whose exact mass matches the query (±10 ppm) and that stay '
             'similar to the parent (Tanimoto ≥ 0.4). Its mean token log-probability doubles as a naturalness '
             'prior for reranking.</p>')
    h.append('<ul><li>Status: training notebook ready for a Colab T4; the Mac GPU ran at &gt; 2 s/step.</li>'
             '<li>Gate: beat 1-edit MRR 0.387 on masked np250, then pass the full replay above.</li>'
             '<li>A Gaussian-mixture "generator" was not built: without a decoder from latent space to '
             'structures it can only rescore, which the LM log-probability already covers.</li></ul>')
    h.append(fig(D.fig_gpt(), 7, 'SMILES GPT (left, masked self-attention) and the constrained edit-generation loop '
                 '(right).'))

    # 8 data, frigid, compute
    h.append('<h2>8. Data, FRIGID and compute</h2>')
    h.append('<h3>8.1 External natural-product spectra</h3>')
    h.append(table(['Item', 'Result'], [
        ['Sources ingested', 'MSnLib v8, GNPS (non-propagated, NIST matches excluded), BMDMS-NP, Vaniya-Fiehn, PlaSMA, '
                             'MultiMS2, TIMS-Bench spike-ins'],
        ['After InChIKey + spectral dedup', '+49,538 spectra but only <b>+67 NP structures</b> (11,793 total)'],
        ['Data-quality audit', '4 of 5 gates pass: max |φ| 0.948 after pruning to 3,176 bits; 85.4% of active bits vary '
                               'inside sibling lists; formula-only R² 0.119; spectrum-blind ranker 1.30× random'],
        ['Unlabelled pools', 'U_meta 1,179 spectra; U_ssl 13.2 M GeMS spectra after the adduct leak guard'],
        ['Excluded', 'TIMS-Bench NIST23 rows (48% of its library file): NIST is banned'],
    ]))
    h.append('<h3>8.2 FRIGID (formula-constrained diffusion, public weights)</h3>')
    h.append(table(['Encoder', 'Hit@1', 'MRR', 'Gate (sim ≥ 0.7, ≤ 30 heavy atoms)'], [
        ['MIST (MassSpecGym)', '0.49', '0.52', '113 molecules at 84% precision'],
        ['MIST (NPLIB1 / CANOPUS)', '0.24', '—', '64% precision'],
    ], 'numt'))
    h.append('<p class="small">Measured on 232 NP examples with the true formula (~99 s/molecule); probably '
             'leakage-inflated. On the leaderboard the rank-2 insert scored 0.504 vs 0.505.</p>')
    h.append('<h3>8.3 Compute notes</h3>')
    h.append('<ul><li>Hybrid trainer on a 4090: the Muon optimizer was launch-bound (60 ms/step). Batched same-shape '
             'updates (21.7 ms) and a vectorised sampler gave 1,430 samples/s at batch 256 (1.66×). '
             'Compiling the graph tower stopped learning.</li>'
             '<li>Pods pull their own data from private Kaggle datasets and publish results back (no uploads '
             'from the Mac). Total GPU spend on the experiments in this report is under $6.</li>'
             '<li>RDKit generation and peak matching are CPU-bound: the 8-core Mac beats a 2-core Colab '
             'runtime; Colab is used only for GPU training.</li></ul>')

    # 9 lessons
    h.append('<h2>9. Lessons and next steps</h2>')
    h.append('<div class="box good"><ul>'
             '<li><b>The leader is very hard to beat.</b> Any change that can move rank 1 needs a likelihood ratio '
             'above ~7.6; every learned arbiter so far reached at most ~2–3 on natural products.</li>'
             '<li><b>Proxy first, leaderboard second.</b> The masked panels reproduced the sign of every past '
             'leaderboard move we checked; numbers on leaky splits did not.</li>'
             '<li><b>Representations collapse on positional isomers.</b> Graph embeddings start with sibling '
             'cosine ≈ 0.9998; regularisers raised rank without improving separation.</li>'
             '<li><b>Generation is ahead of arbitration.</b> 1-edit generation finds the hidden truth in 66% of '
             'natural-product queries; ranking it above v66ag\'s correct answers is the open problem.</li>'
             '<li><b>Next:</b> test the SMILES LM once trained; build a "v66ag is lost" detector (low leader margin '
             '+ strong parent match). With only ~8 positives per panel it is at high risk of overfitting.</li>'
             '<li><b>Final picks (recommendation):</b> a reproduction of the 0.531 notebook plus a hedge.</li>'
             '</ul></div>')

    h.append('<h3>Appendix: code index</h3>')
    h.append(table(['Area', 'Files'], [
        ['Proxy panels and scoring', '<code>analysis/proxy/score_proxy.py</code>, <code>analysis/proxy/out/</code>'],
        ['HybridV2', '<code>newstack/hybrid_v2.py</code>, <code>spec2mol_r_losses_v2.py</code>, '
                     '<code>train_v2.py</code>, <code>hv2_infer.py</code>'],
        ['FragX / rule', '<code>newstack/fragx*.py</code>, <code>newstack/fragdiff.py</code>, '
                         '<code>analysis/fragdiff_eval.py</code>'],
        ['Analog channel', '<code>newstack/site_eval.py</code>, <code>analog_gen.py</code>, <code>gate_eval.py</code>'],
        ['Generation study', '<code>newstack/gen_bench.py</code>, <code>parent_diag.py</code>, '
                             '<code>parent_rank.py</code>, <code>analysis/edit_reach*.py</code>, '
                             '<code>analysis/gb_compare.py</code>'],
        ['SMILES LM', '<code>newstack/gen_lm.py</code>, <code>newstack/colab_lm.ipynb</code>'],
        ['This report', '<code>report/diagrams.py</code>, <code>report/build_report.py</code>'],
    ]))

    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>CASMI26 report</title>'
            f'<style>{CSS}</style></head><body>{"".join(h)}</body></html>')
    out_html = HERE / 'CASMI26_architectures_experiments.html'
    out_html.write_text(html)
    pdf = HERE / 'CASMI26_architectures_experiments.pdf'
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={pdf}', out_html.as_uri()], check=True, capture_output=True)
    print(pdf, pdf.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    build()
