"""Matplotlib analysis of CASMI26 results. Run build_eval.py first.

Figures written to analysis/figs/:
  01_leaderboard.png       every public LB submission vs the competition top
  02_rank_distribution.png where the true structure lands (rank 1, 2-5, ...), hit@k curves
  03_reciprocal_rank.png   reciprocal-rank histogram and bootstrap MRR interval
  04_by_group.png          MRR and top-1 by ion mode, adduct, mass, #spectra, isomer count, class
  05_wrong_top1.png        anatomy of wrong rank-1 answers: isomer or not, similarity, margin
  06_spectra.png           single-spectrum rank by collision energy, peak count, adduct
  07_worst_labels.png      the molecules ranked worst (table)
  08_failures_grid.png     drawings: truth vs predicted rank-1 for the worst misses
  09_data_distribution.png test vs np-examples vs enveda-180 (adducts, m/z, spectra/molecule, CE)
  10_training_curve.png    held-out MRR during spec2mol_r training
usage: python analysis/plots.py
"""
import json, subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / 'analysis/out', ROOT / 'analysis/figs'
FIG.mkdir(parents=True, exist_ok=True)
mol = pd.read_parquet(OUT / 'eval_molecules.parquet')
spec = pd.read_parquet(OUT / 'eval_spectra.parquet')

# ------------------------------------------------------------------ style (reference palette, light)
SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8984', '#e6e5e0'
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
SEQ = ['#cfe1f7', '#9cc3ef', '#5f9de3', '#2a78d6', '#1b5aa8', '#123d73']   # one hue, light -> dark
GOOD, BAD = '#1baf7a', '#e34948'
plt.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 10,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11.5,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 10,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'figure.dpi': 110, 'savefig.dpi': 140, 'savefig.bbox': 'tight'})

def bars(ax, labels, values, color=C[0], fmt='{:.3f}', horiz=False, counts=None):
    pos = np.arange(len(labels))
    if horiz:
        b = ax.barh(pos, values, color=color, height=0.62, edgecolor=SURF, linewidth=2)
        ax.set_yticks(pos, labels); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
        for p, v, n in zip(pos, values, counts if counts is not None else [None] * len(pos)):
            ax.text(v, p, '  ' + fmt.format(v) + (f'  (n={n})' if n is not None else ''), va='center', color=INK2, fontsize=8.5)
    else:
        b = ax.bar(pos, values, color=color, width=0.62, edgecolor=SURF, linewidth=2)
        ax.set_xticks(pos, labels); ax.grid(axis='x', visible=False)
        for p, v in zip(pos, values):
            ax.text(p, v, fmt.format(v), ha='center', va='bottom', color=INK2, fontsize=8.5)
    return b

def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print('wrote', FIG / name)

def boot_mrr(rr, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.choice(rr, (n, len(rr)), replace=True).mean(1)
    return np.percentile(s, [2.5, 97.5])

# ------------------------------------------------------------------ 01 leaderboard
def leaderboard():
    subs = {}
    try:
        txt = subprocess.run(['kaggle', 'competitions', 'submissions', '-c', 'enveda-CASMI26-molecule-id-mass-spectra',
                              '--csv'], capture_output=True, text=True, timeout=60).stdout
        from io import StringIO
        d = pd.read_csv(StringIO(txt))
        d = d[d['status'].astype(str).str.contains('COMPLETE')]
        for _, r in d.iterrows():
            subs[str(r['description']).split(':')[0].strip()] = float(r['publicScore'])
    except Exception as e:
        print('kaggle CLI unavailable, using recorded scores:', e)
    if not subs:
        subs = {'P505': 0.505, 'B': 0.465, 'C': 0.461, 'A': 0.458, 'D': 0.416}
    names = {'P505': 'P505  kozykappa 0.505 stack', 'B': 'B  base, overlay off', 'C': 'C  base + own spec2mol_r (ranks 2-25)',
             'A': 'A  base + upstream overlay', 'D': 'D  own model may change rank 1'}
    items = sorted(subs.items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    cols = [C[0] if k == 'P505' else '#9cc3ef' if k != 'D' else BAD for k, _ in items]
    bars(ax, [names.get(k, k) for k, _ in items], [v for _, v in items], color=cols, horiz=True)
    for x, lab in ((0.562, '#1 on LB  0.562'), (0.527, '#10  0.527'), (0.45, 'target 0.45')):
        ax.axvline(x, color=MUTED, lw=1, ls='--'); ax.text(x, 1.01, lab, color=INK2, fontsize=8, ha='center', transform=ax.get_xaxis_transform())
    ax.set_xlim(0.38, 0.6); ax.set_xlabel('public MRR@25 (≈130 molecules; one molecule ≈ 0.004-0.008)')
    ax.set_title('Public leaderboard: our submissions vs the field', pad=22)
    save(fig, '01_leaderboard.png')

# ------------------------------------------------------------------ 02 rank distribution
def rank_distribution():
    bins = [(1, 1, '1'), (2, 2, '2'), (3, 3, '3'), (4, 5, '4-5'), (6, 10, '6-10'), (11, 25, '11-25'), (26, 10 ** 9, '>25\n(scores 0)')]
    cnt = [int(((mol['rank'] >= a) & (mol['rank'] <= b)).sum()) for a, b, _ in bins]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    b = bars(a1, [l for *_, l in bins], cnt, color=[GOOD] + [C[0]] * 5 + [BAD], fmt='{:d}')
    for rect, c in zip(b, cnt):
        a1.text(rect.get_x() + rect.get_width() / 2, c / 2, f'{100 * c / len(mol):.0f}%', ha='center', color='white',
                fontsize=8.5, fontweight='bold') if c > 8 else None
    a1.set_xlabel('rank of the true structure'); a1.set_ylabel('molecules')
    a1.set_title(f'Where the truth lands\n{len(mol)} held-out natural products, {int(mol.n_cands.median())} candidates each', fontsize=10.5)
    k = np.arange(1, 129)
    for col, lab, c in (('rank', 'all candidates (formula unknown)', C[0]), ('rank_iso', 'same-formula isomers only', C[1])):
        h = [(mol[col] <= kk).mean() for kk in k]
        a2.plot(k, h, color=c, lw=2, label=lab)
        a2.annotate(f'top-1 {h[0]:.0%}', (1, h[0]), xytext=(6, -14 if c == C[0] else 6), textcoords='offset points', color=INK2, fontsize=8.5)
    a2.axvline(25, color=MUTED, lw=1, ls='--'); a2.text(25.5, 0.62, ' metric cut-off 25', color=INK2, fontsize=8)
    a2.set_xscale('log'); a2.set_xticks([1, 2, 5, 10, 25, 50, 128], ['1', '2', '5', '10', '25', '50', '128'])
    a2.set_ylim(0.4, 1.01); a2.set_xlabel('k'); a2.set_ylabel('share with truth in top k'); a2.legend(loc='lower right')
    a2.set_title('Hit@k curve\nshare of molecules with the truth in the top k', fontsize=10.5)
    save(fig, '02_rank_distribution.png')

# ------------------------------------------------------------------ 03 reciprocal rank
def reciprocal_rank():
    lo, hi = boot_mrr(mol['rr'].values)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    vals, cnt = np.unique(np.round(mol['rr'], 3), return_counts=True)
    a1.bar(vals, cnt, width=0.025, color=C[0], edgecolor=SURF, linewidth=1)
    a1.set_xlabel('reciprocal rank (1 = correct at rank 1, 0 = outside top 25)'); a1.set_ylabel('molecules')
    a1.set_title(f'Reciprocal-rank distribution   MRR@25 = {mol.rr.mean():.3f}  (95% CI {lo:.3f}-{hi:.3f})')
    # sampling noise at public-LB size
    rng = np.random.default_rng(1)
    for n, c in ((130, C[1]), (400, C[0])):
        s = rng.choice(mol['rr'].values, (4000, n)).mean(1)
        a2.hist(s, bins=50, color=c, alpha=0.75, label=f'{n} molecules  (sd {s.std():.3f})', edgecolor=SURF, linewidth=0.5)
    a2.set_xlabel('MRR of a random subset'); a2.set_ylabel('bootstrap draws')
    a2.set_title('How noisy is a leaderboard of this size?'); a2.legend()
    save(fig, '03_reciprocal_rank.png')

# ------------------------------------------------------------------ 04 by group
def by_group():
    m = mol.copy()
    m['mass bin'] = pd.cut(m['mass'], [0, 250, 350, 450, 600, 2000], labels=['<250', '250-350', '350-450', '450-600', '>600'])
    m['#spectra'] = pd.cut(m['n_spectra'], [0, 1, 2, 4, 8, 100], labels=['1', '2', '3-4', '5-8', '>8'])
    m['isomers in pool'] = pd.cut(m['n_iso_pool'], [-1, 0, 3, 10, 30, 200], labels=['0', '1-3', '4-10', '11-30', '>30'])
    m['ion mode'] = m['modes'].str.replace(';', ' + ')
    m['main adduct'] = m['adducts'].str.split(';').str[0]
    m['N atoms'] = pd.cut(m['n_N'], [-1, 0, 1, 3, 50], labels=['0', '1', '2-3', '>3'])
    m['stereocentres'] = pd.cut(m['stereo'], [-1, 0, 3, 8, 100], labels=['0', '1-3', '4-8', '>8'])
    groups = ['ion mode', 'mass bin', '#spectra', 'isomers in pool', 'cls', 'main adduct', 'N atoms', 'stereocentres']
    titles = {'cls': 'compound class (SMARTS heuristic)'}
    fig, axes = plt.subplots(4, 2, figsize=(13, 16))
    for ax, g in zip(axes.ravel(), groups):
        t = m.groupby(g, observed=True).agg(mrr=('rr', 'mean'), top1=('rank', lambda r: (r == 1).mean()), n=('rr', 'size'))
        if g in ('cls', 'main adduct'):
            t = t.sort_values('mrr', ascending=False)
        pos = np.arange(len(t))
        ax.barh(pos - 0.18, t['mrr'], height=0.34, color=C[0], label='MRR@25', edgecolor=SURF, linewidth=1.5)
        ax.barh(pos + 0.18, t['top1'], height=0.34, color=C[1], label='top-1 accuracy', edgecolor=SURF, linewidth=1.5)
        for p, (_, r) in zip(pos, t.iterrows()):
            ax.text(max(r.mrr, r.top1) + 0.01, p, f'{r.mrr:.2f} / {r.top1:.2f}   n={int(r.n)}', va='center', fontsize=8, color=INK2)
        ax.set_yticks(pos, [str(i) for i in t.index]); ax.invert_yaxis(); ax.set_xlim(0, 1.25); ax.grid(axis='y', visible=False)
        ax.axvline(mol.rr.mean(), color=MUTED, lw=1, ls='--')
        ax.set_title(titles.get(g, g))
    axes[0, 0].legend(loc='lower right')
    fig.suptitle('Which molecules does the model get right? (dashed = overall MRR; small n = noisy)', x=0.02, ha='left',
                 fontsize=13, fontweight='bold', color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, '04_by_group.png')

# ------------------------------------------------------------------ 05 wrong top-1
def wrong_top1():
    w = mol[mol['rank'] > 1]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4))
    same = int(w['top1_same_formula'].sum())
    bars(a1, ['same formula\n(isomer mix-up)', 'different formula'], [same, len(w) - same], color=[C[1], C[6]], fmt='{:d}')
    a1.set_title(f'Wrong rank-1 answers (n={len(w)}): {same / len(w):.0%} are isomers'); a1.set_ylabel('molecules')
    a2.hist(w['top1_tanimoto'], bins=np.linspace(0, 1, 21), color=C[0], edgecolor=SURF, linewidth=1)
    a2.axvline(w['top1_tanimoto'].median(), color=INK2, lw=1, ls='--')
    a2.text(w['top1_tanimoto'].median(), a2.get_ylim()[1] * 0.92, f'  median {w.top1_tanimoto.median():.2f}', color=INK2, fontsize=8.5)
    a2.set_xlabel('Tanimoto(predicted rank-1, truth)  Morgan+MACCS'); a2.set_ylabel('molecules')
    a2.set_title('How close are the wrong guesses?')
    a3.hist(w['margin'], bins=30, color=BAD, edgecolor=SURF, linewidth=1)
    a3.set_xlabel('score(rank-1) − score(truth)'); a3.set_ylabel('molecules')
    a3.set_title(f'Score margin of misses  ({(w.margin < 1).mean():.0%} within 1 point)')
    fig.tight_layout(); save(fig, '05_wrong_top1.png')

# ------------------------------------------------------------------ 06 per-spectrum
def spectra():
    s = spec.copy()
    s['rr'] = np.where(s['rank'] <= 25, 1 / s['rank'], 0.)
    s['CE (eV)'] = pd.cut(s['ce'], [0, 15, 25, 35, 50, 200], labels=['<15', '15-25', '25-35', '35-50', '>50'])
    s['peaks kept'] = pd.cut(s['n_peaks'], [0, 5, 10, 20, 40, 96], labels=['3-5', '6-10', '11-20', '21-40', '41-96'])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, g in zip(axes, ['CE (eV)', 'peaks kept', 'adduct']):
        t = s.groupby(g, observed=True)['rr'].agg(['mean', 'size'])
        if g == 'adduct':
            t = t.sort_values('mean', ascending=False)
        bars(ax, [str(i) for i in t.index], t['mean'].values, color=C[2], horiz=True, counts=t['size'].values)
        ax.set_xlim(0, 1.05); ax.set_title(f'single-spectrum MRR by {g}')
    mol_mrr = mol.rr.mean()
    fig.suptitle(f'One spectrum alone: MRR {s.rr.mean():.3f}  vs  all spectra of a molecule pooled: {mol_mrr:.3f}',
                 x=0.02, ha='left', fontsize=12, fontweight='bold', color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, '06_spectra.png')

# ------------------------------------------------------------------ 07 worst labels table
def worst_labels():
    w = mol.sort_values(['rank', 'margin'], ascending=[False, False]).head(22)
    cell = [[r.formula, f'{r.mass:.1f}', r.cls, str(r['rank']), str(r.n_iso_pool), str(r.n_spectra),
             (r.smiles[:62] + '…') if len(r.smiles) > 63 else r.smiles] for _, r in w.iterrows()]
    fig, ax = plt.subplots(figsize=(15, 0.36 * len(cell) + 1.2)); ax.axis('off')
    t = ax.table(cellText=cell, colLabels=['formula', 'mass', 'class', 'rank', 'isomers', 'spectra', 'true SMILES'],
                 loc='upper left', cellLoc='left', colLoc='left', colWidths=[0.1, 0.05, 0.13, 0.04, 0.05, 0.05, 0.58])
    t.auto_set_font_size(False); t.set_fontsize(8)
    for (r, c), x in t.get_celld().items():
        x.set_edgecolor(GRID); x.set_facecolor(SURF if r % 2 else '#f3f2ee')
        if r == 0:
            x.set_text_props(color=INK, fontweight='bold')
    ax.set_title('The labels the model gets most wrong (worst rank of the truth)', loc='left')
    save(fig, '07_worst_labels.png')

# ------------------------------------------------------------------ 08 failures grid
def failures_grid():
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
    except ImportError:
        print('rdkit missing, skipping grid'); return
    w = mol[mol['rank'] > 1].sort_values('rank', ascending=False).head(8)
    ms, leg = [], []
    for _, r in w.iterrows():
        ms += [Chem.MolFromSmiles(r.smiles), Chem.MolFromSmiles(r.top1_smiles)]
        leg += [f'TRUTH  {r.formula}  (rank {r["rank"]})', f'PREDICTED #1  {r.top1_formula}  sim {r.top1_tanimoto:.2f}']
    img = Draw.MolsToGridImage(ms, molsPerRow=4, subImgSize=(330, 260), legends=leg)
    img.save(FIG / '08_failures_grid.png'); print('wrote', FIG / '08_failures_grid.png')

# ------------------------------------------------------------------ 09 data distribution
def data_distribution():
    meta = pd.read_parquet(OUT / 'meta_all.parquet')
    test = pd.read_parquet(ROOT / 'data/test.parquet')
    test['ce_mean'] = [float(np.mean(c)) if c is not None and len(c) else np.nan for c in test['collision_energy_ev']]
    test['num_peaks'] = test['ms2_mzs'].map(len)
    sets = {'visible test': test, 'enveda-np-examples': meta[meta.ingest_lib == 'enveda-np-examples'],
            'enveda-180 (train)': meta[meta.ingest_lib == 'enveda-180'],
            'other libraries (train)': meta[~meta.ingest_lib.isin(['enveda-np-examples', 'enveda-180'])]}
    key = {'visible test': 'molecule_id'}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    adds = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
    ax = axes[0, 0]; wdt = 0.2
    for i, (n, d) in enumerate(sets.items()):
        share = d['adduct'].value_counts(normalize=True).reindex(adds).fillna(0)
        ax.bar(np.arange(len(adds)) + (i - 1.5) * wdt, share.values, width=wdt, color=C[i], label=n, edgecolor=SURF, linewidth=1)
    ax.set_xticks(np.arange(len(adds)), adds, rotation=45, ha='right'); ax.set_ylabel('share of spectra')
    ax.set_title('Adduct mix'); ax.legend(fontsize=8); ax.grid(axis='x', visible=False)
    for ax, col, title, rng in ((axes[0, 1], 'precursor_mz', 'precursor m/z', (100, 1200)),
                                (axes[0, 2], 'ce_mean', 'collision energy (eV, mean)', (0, 120)),
                                (axes[1, 0], 'num_peaks', 'peaks per spectrum', (0, 300))):
        for i, (n, d) in enumerate(sets.items()):
            v = d[col].dropna().clip(*rng)
            ax.hist(v, bins=60, range=rng, density=True, histtype='step', lw=2, color=C[i], label=n)
        ax.set_title(title); ax.set_ylabel('density'); ax.set_yticks([])
    axes[0, 1].legend(fontsize=8)
    ax = axes[1, 1]
    for i, (n, d) in enumerate(sets.items()):
        k = d.groupby(key.get(n, 'inchikey14')).size().clip(upper=20)
        vals = k.value_counts(normalize=True).sort_index()
        ax.plot(vals.index, vals.values, marker='o', ms=4, lw=2, color=C[i], label=n)
    ax.set_xlabel('spectra per molecule (capped at 20)'); ax.set_ylabel('share of molecules'); ax.set_title('Spectra per molecule')
    ax = axes[1, 2]
    lib = meta.groupby('ingest_lib').agg(spectra=('inchikey14', 'size'), molecules=('inchikey14', 'nunique')).sort_values('spectra')
    pos = np.arange(len(lib))
    ax.barh(pos - 0.2, lib['spectra'] / 1e3, height=0.38, color=C[0], label='spectra (k)')
    ax.barh(pos + 0.2, lib['molecules'] / 1e3, height=0.38, color=C[1], label='structures (k)')
    ax.set_yticks(pos, lib.index); ax.set_xscale('log'); ax.set_xlabel('thousands (log)'); ax.legend(fontsize=8)
    ax.set_title('Training libraries'); ax.grid(axis='y', visible=False)
    fig.suptitle('Data distribution: visible test mirrors enveda-180; the hidden test is timsTOF natural products (closest: enveda-np-examples)',
                 x=0.02, ha='left', fontsize=13, fontweight='bold', color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, '09_data_distribution.png')

# ------------------------------------------------------------------ 10 training curve
def training_curve():
    h = pd.DataFrame(json.loads((ROOT / 'runs/spec2mol_r_v1/history.json').read_text()))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for col, lab, c in (('mrr_tims', 'held-out enveda-180 (timsTOF)', C[0]), ('mrr_np', 'held-out np-examples', C[1])):
        ax.plot(h['minutes'] / 60, h[col], color=c, lw=2, marker='o', ms=3, label=lab)
        ax.text(h['minutes'].iloc[-1] / 60, h[col].iloc[-1], f'  {h[col].iloc[-1]:.3f}', color=INK2, va='center', fontsize=8.5)
    ax.set_xlabel('hours of training (Kaggle T4)'); ax.set_ylabel('MRR@25 (128 candidates)'); ax.legend(loc='lower right')
    ax.set_title('spec2mol_r training: held-out MRR plateaus after ~1.5 h')
    save(fig, '10_training_curve.png')

if __name__ == '__main__':
    for f in (leaderboard, rank_distribution, reciprocal_rank, by_group, wrong_top1, spectra, worst_labels,
              failures_grid, data_distribution, training_curve):
        f()
