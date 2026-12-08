#!/usr/bin/env python3
"""Proxy kernels with our model-free candidates injected BEFORE v66ag's top-60 shortlist.

  python analysis/proxy/make_inject_kernel.py [--n 5] [--tau 0.8]   # writes kernels/proxy_inj_{np250,vis400}

Hook point: the frozen 0.465 pipeline's Engine.generate() (class-3 derivative generator). Our candidates are appended
to its output, so they get every engine feature (FPNet f.z, fragments, analog propagation, is_gen flags), are scored
by v66ag's own 4-booster LightGBM ranker, and only reach the top 60 -> PubChem merge -> fusion -> ICE/GL if that
ranker puts them there. No forced ranks. Gate: v66ag's own analog-channel direct score < tau (no labels).
Fail-safe: if V.run raises with injection on, the molecule is rerun without it.
"""
import argparse, copy, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import layers_lib as L  # noqa: E402
import make_proxy_kernel as MP  # noqa: E402

RUN_LINE = 'C, X, F, names, info = V.run(spectra, target)'
ENGINE_LINE = 'L, E = _external_reference_engine(_EXTERNAL_REFERENCE_STATE, L, P, tfp, bank)'
DONE_LINE = "print('errors', n_err, '| popularity re-ranked lists', n_pp)"

HOOK = r'''
# ===== newstack pre-shortlist injection: our candidates enter Engine.generate() =====
import collections as _ns_col, types as _ns_types, json as _ns_json
_NS_INJ = _ns_json.loads(__NS_JSON__)
_NS_CUR = {'mid': None}
_NS_AUD = _ns_col.Counter()
def _ns_generate(self, analogs, target, exclude_keys, _orig=E.generate):
    out = _orig(analogs, target, exclude_keys)
    smis = _NS_INJ.get(_NS_CUR['mid']) or []
    if not smis or not analogs:
        return out
    try:
        from casmi import chem as _c, frag as _f
        tol = max(self.cfg.gen_tol_da, target * self.cfg.ppm_win * 1e-6)
        seen = set(exclude_keys) | {g['key'] for g in out}
        par = analogs[0]
        pfp = np.unpackbits(self.train_fp[par[0]])[:self.pool.nbits].astype(np.float32)
        for s in smis:
            std = _c.standardize_smiles(s)
            k = _c.score_key(std) if std else None
            if k is None:
                _NS_AUD['bad'] += 1; continue
            if k in seen:
                _NS_AUD['already_candidate'] += 1; continue
            p = _c.mol_props(std)
            if p is None or abs(p[1] - target) > tol:
                _NS_AUD['mass_off'] += 1; continue
            fp = _c.raw_fingerprint(std)
            if fp is None:
                _NS_AUD['bad'] += 1; continue
            fp = fp[self.pool.bits].astype(np.float32)
            inter = float((fp * pfp).sum()); tan = inter / (fp.sum() + pfp.sum() - inter + 1e-9)
            seen.add(k)
            out.append(dict(smiles=std, key=k, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp,
                            frags=_f.fragments_for_smiles(std), sim=float(par[1]), steps=1, tan=tan,
                            parent=int(par[0])))
            _NS_AUD['added'] += 1
    except Exception as _e:
        _NS_AUD['hook_error'] += 1
        print('[ns-inject] hook error', repr(_e), flush=True)
    return out
E.generate = _ns_types.MethodType(_ns_generate, E)
print('[ns-inject] generate() hooked; molecules with candidates:', len(_NS_INJ), flush=True)
'''


def build_inj(panel, n, tau):
    ours = json.loads((ROOT / f'newstack/out/analogs_{panel}.json').read_text())
    gate = json.loads((ROOT / f'runs/proxy_{panel}/analog_cands.json').read_text())
    inj = {}
    for mid, a in ours.items():
        if gate.get(mid, {}).get('direct', 1.0) >= tau:
            continue
        smis = [t[1] for t in (a.get('top') or [])][:n]   # only our ranked list, never the label fields
        if smis:
            inj[mid] = smis
    return inj


def make_fn(inj):
    hook = HOOK.replace('__NS_JSON__', repr(json.dumps(inj)))
    hits = {'engine': 0, 'run': 0}

    def fn(text, name):
        if ENGINE_LINE in text and 'def rank_score' in text:
            assert text.count(ENGINE_LINE) == 1
            anchor = re.search(r"^print\('engine ready;.*$", text, re.M)
            assert anchor, 'engine-ready anchor missing'
            text = text[:anchor.end()] + '\n' + hook + text[anchor.end():]
            hits['engine'] += 1
        if RUN_LINE in text and 'POOLPOP_MU' in text:
            assert text.count(RUN_LINE) == 1
            m = re.search(r'^([ \t]*)' + re.escape(RUN_LINE) + r'$', text, re.M)
            ind = m.group(1)
            rep = (f"{ind}_NS_CUR['mid'] = str(mid)\n"
                   f"{ind}try:\n{ind}    {RUN_LINE}\n"
                   f"{ind}except Exception as _ns_e:\n"
                   f"{ind}    _NS_AUD['retry_without'] += 1; _NS_CUR['mid'] = None\n"
                   f"{ind}    print('[ns-inject] retry without injection', mid, repr(_ns_e), flush=True)\n"
                   f"{ind}    {RUN_LINE}\n"
                   f"{ind}_NS_CUR['mid'] = None")
            text = text[:m.start()] + rep + text[m.end():]
            assert DONE_LINE in text
            text = text.replace(DONE_LINE, DONE_LINE + "\nprint('[ns-inject] audit', dict(_NS_AUD), flush=True)")
            hits['run'] += 1
        return text
    return fn, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--tau', type=float, default=0.8)
    a = ap.parse_args()
    meta0 = json.loads(MP.META.read_text())
    setup = (Path(__file__).parent / 'proxy_setup.py').read_text()
    for panel in ('np250', 'vis400'):
        nb = json.loads(MP.SRC.read_text())
        MP_log = L.patch_notebook(nb, MP.rewrite)
        inj = build_inj(panel, a.n, a.tau)
        fn, hits = make_fn(inj)
        log = L.patch_notebook(nb, fn)
        assert hits == {'engine': 1, 'run': 1}, hits
        nb['cells'].insert(1, MP.code_cell(setup.replace('__PANEL__', panel)))
        nb['cells'].append(MP.code_cell(MP.CAPTURE))
        MP.verify(nb)
        out = ROOT / f'kernels/proxy_inj_{panel}'
        out.mkdir(parents=True, exist_ok=True)
        slug = f'casmi26-proxy-inj-{panel}'
        (out / f'{slug}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1))
        meta = {k: v for k, v in meta0.items() if k != 'id_no'}
        meta.update(id=f'meherdeepak2005/{slug}', title=slug, code_file=f'{slug}.ipynb', is_private=True)
        meta['dataset_sources'] = meta0['dataset_sources'] + [MP.PANEL_DATASET]
        (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
        print(panel, 'injected molecules', len(inj), 'cands', sum(map(len, inj.values())),
              '| layers patched', len(log), '| out', out)


if __name__ == '__main__':
    main()
