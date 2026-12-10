"""SVG architecture diagrams in the style of the classic pre-LN Transformer figure
(green Norm, yellow FFN, blue attention, red masked attention, dashed residual sub-layers, (+) joins, Nx blocks)."""
from html import escape

FONT = "Verdana, 'DejaVu Sans', Arial, sans-serif"
STY = {
    'norm': ('#d5e8d4', '#82b366'), 'ffn': ('#fff2cc', '#d6b656'), 'attn': ('#dae8fc', '#6c8ebf'),
    'mask': ('#f8cecc', '#b85450'), 'plain': ('#ffffff', '#000000'), 'graph': ('#e1d5e7', '#9673a6'),
    'gray': ('#f5f5f5', '#666666'), 'head': ('#ffe6cc', '#d79b00'), 'rule': ('#f0f0f0', '#555555'),
}
_N = [0]


class SVG:
    def __init__(self, w, h):
        _N[0] += 1
        self.id = f'ah{_N[0]}'
        self.w, self.h, self.el = w, h, []
        self.vb = (0, 0, w, h)

    def crop(self, y0, y1):
        self.vb = (0, y0, self.w, y1 - y0)

    def text(self, x, y, t, fs=13, anchor='middle', bold=True, color='#000', italic=False):
        lines = t.split('\n')
        lh = fs * 1.22
        y0 = y - (len(lines) - 1) * lh / 2
        for i, ln in enumerate(lines):
            self.el.append(f'<text x="{x:.1f}" y="{y0 + i * lh:.1f}" font-family="{FONT}" font-size="{fs}" '
                           f'font-weight="{"bold" if bold else "normal"}" {"font-style=\"italic\"" if italic else ""} '
                           f'fill="{color}" text-anchor="{anchor}" dominant-baseline="central">{escape(ln)}</text>')

    def box(self, cx, cy, w, h, t, kind='plain', fs=13, rx=7, sw=2):
        fill, stroke = STY[kind]
        self.el.append(f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w}" height="{h}" rx="{rx}" '
                       f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        self.text(cx, cy, t, fs)

    def line(self, pts, arrow=True, dash=False, color='#000', sw=2):
        d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        self.el.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
                       f'{"stroke-dasharray=\"6,4\"" if dash else ""} stroke-linejoin="round" '
                       f'{f"marker-end=\"url(#{self.id})\"" if arrow else ""}/>')

    def plus(self, cx, cy, r=16):
        self.el.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="#000" stroke-width="2"/>')
        self.text(cx, cy + 1, '+', 18)

    def wave(self, cx, cy, r=20):
        self.el.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="#000" stroke-width="2"/>')
        self.el.append(f'<path d="M{cx - 13},{cy} C{cx - 8},{cy - 14} {cx - 2},{cy - 14} {cx},{cy} '
                       f'S{cx + 8},{cy + 14} {cx + 13},{cy}" fill="none" stroke="#000" stroke-width="2"/>')

    def dashed(self, x, y, w, h, rx=16):
        self.el.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="none" '
                       f'stroke="#000" stroke-width="2" stroke-dasharray="7,5"/>')

    def group(self, x, y, w, h, color, rx=26):
        self.el.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="none" '
                       f'stroke="{color}" stroke-width="2.5"/>')

    def render(self):
        defs = (f'<defs><marker id="{self.id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 L3,5 z" fill="#000"/>'
                f'</marker></defs>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{" ".join(map(str, self.vb))}" '
                f'width="100%" style="max-height:100%">{defs}{"".join(self.el)}</svg>')


# ---------------------------------------------------------------------------------------------------------------
def sublayer(s, cx, y, W, op, kind, qkv=None, op_h=64, note=None):
    """Pre-LN residual sub-layer drawn upward from entry y. Returns (exit_y, info)."""
    info = {}
    split = y - 14
    s.line([(cx, y), (cx, y - 26)])
    s.box(cx, y - 46, W, 40, 'Norm', 'norm')
    ntop = y - 66
    if qkv:
        br = y - 86
        lab = y - 99
        a0, a1 = y - 108, y - 128
        xs = (cx - 52, cx, cx + 52)
        if qkv == 'self':
            s.line([(cx, ntop), (cx, br)], arrow=False)
            s.line([(xs[0], br), (xs[2], br)], arrow=False)
            for x in xs:
                s.line([(x, br), (x, lab + 8)], arrow=False)
        else:                                       # cross: Q from the norm, K/V from the memory bus
            s.line([(cx, ntop), (cx, ntop - 8), (xs[2], ntop - 8), (xs[2], lab + 8)], arrow=False)
            s.line([(xs[0], br), (xs[1], br)], arrow=False)
            for x in xs[:2]:
                s.line([(x, br), (x, lab + 8)], arrow=False)
            info['kv'] = (xs[0], br)
        for x, t in zip(xs, 'VKQ'):
            s.text(x, lab, t, 12)
            s.line([(x, a0), (x, a1)])
        obot = a1
    else:
        s.line([(cx, ntop), (cx, ntop - 30)])
        obot = ntop - 30
    otop = obot - op_h
    s.box(cx, (obot + otop) / 2, W, op_h, op, kind)
    if note:
        s.text(cx - W / 2 - 10, (obot + otop) / 2, note, 10, anchor='end', bold=False, italic=True, color='#444')
    pc = otop - 30
    s.line([(cx, otop), (cx, pc + 16)])
    s.plus(cx, pc)
    rx = cx + W / 2 + 22
    s.line([(cx, split), (rx, split), (rx, pc), (cx + 17, pc)])
    s.dashed(cx - W / 2 - 14, pc - 26, W + 50, y - 6 - (pc - 26))
    return pc - 16, info


def tower(s, cx, y, W, inp, embed, subs, nx, color, posenc='left', top=('Norm',), heads=None, nx_side='left',
          title=None):
    """Full encoder/decoder stack, bottom-up. subs: list of dicts for sublayer(). Returns dict of anchors."""
    out = {}
    s.text(cx, y, inp, 13)
    s.line([(cx, y - 14), (cx, y - 40)])
    s.box(cx, y - 70, W, 58, embed, 'plain')
    yy = y - 99
    if posenc:
        pc = yy - 34
        s.line([(cx, yy), (cx, pc + 16)])
        s.plus(cx, pc)
        sx = cx - W / 2 - 30 if posenc == 'left' else cx + W / 2 + 30
        s.wave(sx, pc)
        s.line([(sx + (20 if posenc == 'left' else -20), pc), (cx + (-17 if posenc == 'left' else 17), pc)])
        lab = 'Positional\nEncoding' if posenc is True or posenc in ('left', 'right') else posenc
        s.text(sx + (-30 if posenc == 'left' else 30), pc, 'Positional\nEncoding', 12,
               anchor='end' if posenc == 'left' else 'start')
        yy = pc - 16
    s.line([(cx, yy), (cx, yy - 18)], arrow=False)
    g_bot = yy - 18
    cur = g_bot - 10
    s.line([(cx, g_bot), (cx, cur)], arrow=False)
    for i, sp in enumerate(subs):
        cur, info = sublayer(s, cx, cur, W, **sp)
        if 'kv' in info:
            out.setdefault('kv', []).append(info['kv'])
        if i < len(subs) - 1:
            s.line([(cx, cur), (cx, cur - 4)], arrow=False)
            cur -= 4
    g_top = cur - 10
    s.line([(cx, cur), (cx, g_top)], arrow=False)
    s.group(cx - W / 2 - 26, g_top, W + 74, g_bot - g_top, color)
    nxx = cx - W / 2 - 40 if nx_side == 'left' else cx + W / 2 + 62
    s.text(nxx, (g_top + g_bot) / 2, f'{nx}\n"Layers"', 13, anchor='end' if nx_side == 'left' else 'start')
    yy = g_top
    for t in top:
        s.line([(cx, yy), (cx, yy - 26)])
        s.box(cx, yy - 46, W, 40, t, 'norm' if t == 'Norm' else 'plain')
        yy -= 66
    out['top'] = yy
    out['g'] = (g_top, g_bot)
    if heads:
        hy = yy - 60
        n = len(heads)
        hw = min(150, (W + 120) / n - 10)
        span = (n - 1) * (hw + 12)
        for i, (t, k) in enumerate(heads):
            hx = cx - span / 2 + i * (hw + 12)
            s.line([(cx, yy), (cx, yy - 16), (hx, yy - 16), (hx, hy + 24)])
            s.box(hx, hy, hw, 48, t, k, fs=11)
        out['heads_y'] = hy - 24
        out['heads_x'] = [cx - span / 2 + i * (hw + 12) for i in range(n)]
        yy = hy - 24
    if title:
        s.text(cx, yy - 26, title, 14)
    return out


# ---------------------------------------------------------------------------------------------------------------
def fig_pipeline():
    s = SVG(980, 1180)
    cx = 420
    W = 470
    s.text(cx, 1160, 'Test spectra  (1–16 timsTOF MS/MS per molecule, 10 adducts)', 13)
    s.line([(cx, 1146), (cx, 1120)])
    s.box(cx, 1090, W, 56, 'Precursor → neutral mass, adduct & formula inference', 'plain')
    s.line([(cx, 1062), (cx, 1036)])
    # candidate generation row
    s.group(cx - W / 2 - 20, 900, W + 40, 136, '#d79b00')
    s.text(cx, 922, 'Candidate generation', 13)
    for i, (t, k) in enumerate([('Library search\n(train spectra)', 'attn'), ('PubChem / COCONUT\nformula pool', 'gray'),
                                ('Analog channel\n46 rule edits (c32)', 'graph')]):
        x = cx - 160 + i * 160
        s.box(x, 975, 148, 64, t, k, fs=11)
    s.line([(cx, 900), (cx, 872)])
    s.group(cx - W / 2 - 20, 740, W + 40, 132, '#82b366')
    s.text(cx, 762, 'Feature stack: four LightGBM scorers', 13)
    for i, t in enumerate(['APRIOR\nc20', 'NPX\nc22', 'NPF\nc23', 'Analog\nc32']):
        x = cx - 177 + i * 118
        s.box(x, 815, 104, 58, t, 'ffn', fs=12)
    s.line([(cx, 740), (cx, 712)])
    s.box(cx, 684, W, 56, 'Engine-1 LightGBM ranker  (top-60 list)', 'head')
    s.line([(cx, 656), (cx, 630)])
    s.box(cx, 598, W, 64, 'ICE + GLACIER forward-simulation rerank\n(cell 42: the last place a model may be wired)', 'attn')
    s.line([(cx, 566), (cx, 540)])
    s.box(cx, 510, W, 60, 'Leader-safe neural overlay\nspec2mol_r RRF on ranks 2–25 (W_TOP 0.25, W_MID 0.75)', 'mask')
    s.line([(cx, 480), (cx, 454)])
    s.group(cx - W / 2 - 20, 288, W + 40, 166, '#6c8ebf')
    s.text(cx, 310, 'Public 0.531 notebook additions', 13)
    s.box(cx, 350, W - 20, 40, 'Six-scorer fusion: ICE, GL, V10, V9, V7 CrossPhys, V11', 'plain', fs=11)
    s.box(cx, 400, W - 20, 40, 'STRAT weak group (answer at rank 1 or missing)', 'plain', fs=11)
    s.box(cx, 440 - 2, W - 20, 30, 'Rank-1 swap on ICE-blind lists (4/4 agree, cap 15, guard 0.825)', 'plain', fs=10)
    s.line([(cx, 288), (cx, 262)])
    s.box(cx, 234, W, 56, 'submission.csv: 25 ranked SMILES per molecule  →  MRR@25', 'plain')
    # our probes (right side)
    px = 810
    probes = [(975, 'Edit generation\n+ parent retrieval\n(this week)', 'graph'),
              (690, 'Pre-ICE/GL injection\nrank 2: np −0.008\nvis −0.024 (dead)', 'mask'),
              (510, 'Own spec2mol_r v1\nLB 0.461 vs 0.465\nrank-1 fusion 0.416', 'mask'),
              (380, 'FragX rank-1 swap\nsplit-B AUC 0.705\n(gate failed)', 'mask'),
              (234, 'Tail insert of\nour analogs\n(neutral)', 'gray')]
    s.text(px, 178, 'Where we probed', 13)
    for y, t, k in probes:
        s.box(px, y, 180, 74, t, k, fs=11)
        s.line([(px - 90, y), (cx + W / 2 + 6, y)], dash=True)
    s.crop(160, 1180)
    return s.render()


def fig_spec2mol():
    s = SVG(980, 980)
    a = tower(s, 260, 960, 220, 'Peak list (m/z, intensity)', 'Peak embeddings\n+ meta (adduct, CE)',
              [dict(op='Multi-Headed\nSelf-Attention', kind='attn', qkv='self'),
               dict(op='Feed-Forward\nNetwork', kind='ffn')],
              '4x', '#d79b00', posenc=False, heads=[('Spectrum\nembedding z', 'head'), ('Fingerprint\nlogits', 'head')])
    cx = 720
    s.text(cx, 960, 'Candidate SMILES', 13)
    s.line([(cx, 946), (cx, 920)])
    s.box(cx, 890, 240, 58, 'Morgan r2 + MACCS\n2,215 bits', 'plain')
    s.line([(cx, 861), (cx, 820)])
    s.group(cx - 140, 500, 280, 320, '#82b366')
    y = 790
    for t, k in [('Linear', 'plain'), ('Norm + GELU', 'norm'), ('Linear', 'plain'), ('Norm + GELU', 'norm'),
                 ('Linear → 256', 'plain')]:
        s.box(cx, y, 220, 40, t, k)
        if y > 560:
            s.line([(cx, y - 20), (cx, y - 40)])
        y -= 60
    s.text(cx + 160, 660, 'MLP\ntower', 13, anchor='start')
    s.line([(cx, 500), (cx, 470)])
    s.box(cx, 445, 240, 46, 'Molecule embedding e', 'head', fs=12)
    sc_y = 110
    s.box(500, sc_y, 380, 70, 'score = z·e / τ  (+ fingerprint agreement)\n6.88 M parameters', 'attn')
    hx0, hx1 = a['heads_x']
    s.line([(hx0, a['heads_y']), (hx0, 175), (440, 175), (440, sc_y + 36)])
    s.line([(hx1, a['heads_y']), (hx1, 192), (480, 192), (480, sc_y + 36)])
    s.line([(cx, 422), (cx, 175), (560, 175), (560, sc_y + 36)])
    s.line([(500, sc_y - 35), (500, sc_y - 62)])
    s.text(500, sc_y - 76, 'Leader-safe RRF into ranks 2–25', 13)
    s.crop(18, 980)
    return s.render()


def fig_hybrid_v1():
    s = SVG(1000, 1060)
    a = tower(s, 270, 1040, 230, 'Peak tokens: m/z, intensity,\nneutral loss, Fourier features',
              'Peak projection\n+ CLS (meta, adduct)',
              [dict(op='Multi-Headed\nSelf-Attention\n+ m/z-difference bias', kind='attn', qkv='self', op_h=74),
               dict(op='SwiGLU FFN\n(640)', kind='ffn')],
              '4x', '#d79b00', posenc=False,
              heads=[('z  (256)', 'head'), ('FP logits\n(3,239)', 'head'), ('24\ndescriptors', 'head')])
    cx = 720
    s.text(cx, 1040, 'Candidate molecule graph', 13)
    s.line([(cx, 1026), (cx, 1000)])
    s.box(cx, 972, 230, 52, 'Atom & bond features', 'plain')
    s.line([(cx, 946), (cx, 916)])
    s.group(cx - 140, 690, 280, 226, '#9673a6')
    s.box(cx, 860, 230, 64, 'Bond message passing\n(width 192)', 'graph')
    s.text(cx + 152, 860, '7x\nhops', 13, anchor='start')
    s.line([(cx, 828), (cx, 790)])
    s.box(cx, 760, 230, 56, 'Pool: mean / √sum / max', 'graph', fs=12)
    s.line([(cx, 732), (cx, 558)])
    s.box(cx - 205, 630, 130, 60, 'FP MLP\nbit-drop 0.4', 'ffn', fs=11)
    s.box(cx + 205, 630, 130, 60, 'Descriptors\nfed ×3', 'gray', fs=11)
    s.line([(cx - 205, 600), (cx - 205, 530), (cx - 131, 530)])
    s.line([(cx + 205, 600), (cx + 205, 530), (cx + 131, 530)])
    s.box(cx, 530, 260, 56, 'Readout → e  (256)', 'head')
    s.text(cx, 470, 'Molecule tower  (4.23 M of 8.33 M params)', 13)
    sc = 175
    s.box(500, sc, 520, 70, 'score = z·e / 0.1  +  2 · (fp · logits) / 3239', 'attn')
    s.line([(a['heads_x'][0], a['heads_y']), (a['heads_x'][0], sc + 58), (300, sc + 58), (300, sc + 36)])
    s.line([(a['heads_x'][1], a['heads_y']), (a['heads_x'][1], sc + 36)])
    s.line([(cx, 502), (cx, sc + 36)])
    s.box(500, 62, 620, 82, 'Diagnosis: embedding collapsed to 15–20 effective dims of 256;\n'
                             'truth vs sibling cosine 0.997–0.999; emb term varies 55–71× more than FP term;\n'
                             'descriptors constant inside a mass-matched list (16/24 with VIF > 10)', 'mask', fs=11)
    s.line([(500, sc - 35), (500, 103)])
    s.crop(14, 1060)
    return s.render()


def fig_hybrid_v2():
    s = SVG(1060, 1500)
    a = tower(s, 260, 1480, 220, 'Peaks + meta', 'Peak MLP (8 + Fourier)\n+ meta token',
              [dict(op='Multi-Headed\nSelf-Attention\n+ m/z pair bias', kind='attn', qkv='self', op_h=74),
               dict(op='SwiGLU FFN\n(512)', kind='ffn')],
              '4x', '#d79b00', posenc=False,
              heads=[('z1 (64)\nglobal', 'head'), ('z2 (128)\nsibling', 'head'), ('FP logits\n(3,176)', 'head')],
              title='Spectrum encoder (M: width 256, 8 heads)')
    cx = 760
    b = tower(s, cx, 1480, 220, 'Candidate graph', 'Atom (34) / bond (9)\n+ RWSE embeddings',
              [dict(op='Bond Message\nPassing (local)', kind='graph'),
               dict(op='Global Attention\n+ SPD bias', kind='attn', qkv='self'),
               dict(op='SwiGLU FFN', kind='ffn')],
              '4x', '#9673a6', posenc=False, nx_side='right',
              top=('JK concat → attention pool', 'BN + max + ZCA whitening'), title=None)
    y = b['top']
    s.line([(cx, y), (cx, y - 24)])
    s.box(cx, y - 52, 220, 56, 'FiLM (γ, β) from\n(adduct, CE) + UNKNOWN', 'mask', fs=12)
    y2 = y - 80
    xs = [cx - 120, cx, cx + 120]
    for x, t in zip(xs, ['e1 (64)\nGNN + FP MLP', 'e2 (128)\nGNN only', 'e3 (64)\nGNN only']):
        s.line([(cx, y2), (cx, y2 - 14), (x, y2 - 14), (x, y2 - 36)])
        s.box(x, y2 - 62, 112, 52, t, 'head', fs=11)
    s.text(cx, y2 - 112, 'Molecule tower (GraphGPS variant)', 13)
    ly = 262
    s.box(530, ly, 1000, 120,
          'L = 1.0·L_list_res + 0.5·L_fp + 0.5·L_peak + 0.25·L_global + 0.03·L_KoLeo\n'
          'L_list_res: CE over 1 true + 31 same-formula siblings,  s = sg(s_fp)/τ_fp + sg(⟨z1,e1⟩)/τ1 + ⟨z2,e2⟩/τ2\n'
          'L_peak: decoder f(e3, φ(m/z, NL, CE, adduct)) → log(1+I) with hard negative m/z\n'
          'L_global: multi-positive SigLIP on (z1, e1);  L_KoLeo: repulsion on e2 among siblings', 'attn', fs=12)
    s.crop(192, 1500)
    return s.render()


def fig_fragx():
    s = SVG(1060, 1240)
    # fragment tower (left), peak tower (right) feeding the cross block
    fx = 250
    s.text(fx, 1220, 'Candidate isomer SMILES', 13)
    s.line([(fx, 1206), (fx, 1180)])
    s.box(fx, 1150, 250, 58, 'Enumerate 1–2 bond breaks\n(3 if small), dedup formula', 'rule', fs=11)
    s.line([(fx, 1121), (fx, 1095)])
    s.box(fx, 1068, 250, 52, 'Fragment tokens ≤ 192\n14 feats + Fourier(mass)', 'plain', fs=11)
    s.line([(fx, 1042), (fx, 1022)], arrow=False)
    cur, _ = sublayer(s, fx, 1022, 210, 'Multi-Headed\nSelf-Attention', 'attn', qkv='self', op_h=56)
    s.text(fx - 128, 920, '1x', 13, anchor='end')
    s.line([(fx, cur), (fx, cur - 20)])
    s.box(fx, cur - 44, 210, 46, '[NULL] ⊕ fragments\n= memory', 'gray', fs=11)
    mem_y = cur - 67
    px = 760
    s.text(px, 1220, 'Query spectrum peaks', 13)
    s.line([(px, 1206), (px, 1180)])
    s.box(px, 1150, 250, 58, 'm/z, intensity, mode\nFourier(24) → MLP', 'plain', fs=11)
    s.line([(px, 1121), (px, 1101)], arrow=False)
    cur2, _ = sublayer(s, px, 1101, 210, 'Multi-Headed\nSelf-Attention', 'attn', qkv='self', op_h=56)
    s.line([(px, cur2), (px, cur2 - 4)], arrow=False)
    cur2, _ = sublayer(s, px, cur2 - 4, 210, 'Feed-Forward\nNetwork', 'ffn', op_h=56)
    s.text(px + 160, 960, '2x', 13, anchor='start')
    # cross stack above peaks
    s.line([(px, cur2), (px, cur2 - 14)], arrow=False)
    g_bot = cur2 - 14
    c3, info = sublayer(s, px, g_bot - 6, 210, 'Multi-Headed\nCross-Attention', 'attn', qkv='cross', op_h=60)
    s.line([(px, c3), (px, c3 - 4)], arrow=False)
    c4, _ = sublayer(s, px, c3 - 4, 210, 'Feed-Forward\nNetwork', 'ffn', op_h=56)
    s.group(px - 131, c4 - 10, 284, g_bot - (c4 - 10), '#6c8ebf')
    s.text(px + 166, (g_bot + c4) / 2, '3x\n"Layers"', 13, anchor='start')
    kx, ky = info['kv']
    s.line([(fx, mem_y), (fx, ky), (kx, ky)])
    # mass-match bias
    by = ky - 80
    s.box(fx + 10, by, 290, 78, 'Attention bias per head:\nppm RBF(16) of |peak − fragment ion|\n'
                                '+ H-shift k ∈ −2..2 → MLP', 'mask', fs=11)
    s.line([(fx + 155, by), (px - 106, by)], dash=True)
    s.line([(px, c4), (px, c4 - 26)])
    s.box(px, c4 - 50, 230, 46, 'Pool peaks ⊕ pool fragments', 'norm', fs=11)
    s.line([(px, c4 - 73), (px, c4 - 97)])
    s.box(px, c4 - 120, 230, 44, 'LN → MLP → score s_k', 'plain', fs=12)
    s.line([(px, c4 - 142), (px, c4 - 166)])
    s.box(px, c4 - 190, 300, 46, 'Listwise CE over K = 8 isomers', 'head', fs=12)
    s.text(fx, c4 - 120, 'd = 128, 4 heads, 1.27 M params\nTrained 20k steps on an A40 ($0.45)', 12,
           bold=False, italic=True)
    return s.render()


def fig_gpt():
    s = SVG(1000, 1020)
    a = tower(s, 300, 1000, 230, 'Shifted SMILES tokens\n(406k NP + library, panel removed)', 'Token\nEmbeddings',
              [dict(op='Masked\nMulti-Headed\nSelf-Attention', kind='mask', qkv='self', op_h=74),
               dict(op='Feed-Forward\nNetwork (1024)', kind='ffn')],
              '6x', '#82b366', posenc='right', top=('Norm', 'Linear'), title=None)
    s.line([(300, a['top']), (300, a['top'] - 30)])
    s.text(300, a['top'] - 46, 'Next-token log-probs', 13)
    cx = 790
    steps = [('Parent from library\n(top-N by mod. cosine)', 'plain'),
             ('Random-rooted SMILES;\nkeep 55 / 70 / 85 % prefix', 'gray'),
             ('Sample continuation\n(top-k 40, T = 1)', 'mask'),
             ('Exact mass = query ± 10 ppm\nTanimoto to parent ≥ 0.4', 'rule'),
             ('Candidate + mean token\nlog-prob prior', 'head')]
    y = 900
    s.text(cx, 960, 'Constrained edit generation', 13)
    for i, (t, k) in enumerate(steps):
        s.box(cx, y, 270, 70, t, k, fs=11)
        if i < len(steps) - 1:
            s.line([(cx, y - 35), (cx, y - 75)])
        y -= 110
    s.line([(cx - 135, 680), (468, 680)], dash=True)
    s.text(560, 655, 'prefix in, samples out', 11, bold=False, italic=True)
    s.crop(150, 1020)
    return s.render()


def fig_sitegen():
    s = SVG(1000, 1100)
    cx = 380
    W = 420
    s.text(cx, 1080, 'Query spectra (one molecule)', 13)
    s.line([(cx, 1066), (cx, 1040)])
    s.box(cx, 1010, W, 56, 'Neutral mass m_q, ppm window (10 ppm)', 'plain')
    s.line([(cx, 982), (cx, 956)])
    s.group(cx - W / 2 - 20, 780, W + 40, 176, '#d79b00')
    s.text(cx, 800, 'Parent retrieval', 13)
    s.box(cx, 850, W - 20, 44, 'Library structures at m_q − Δ(edit), 1–2 rule edits', 'gray', fs=11)
    s.box(cx, 906, W - 20, 44, 'Modified cosine vs query (shift = m_q − m_parent)', 'attn', fs=11)
    s.text(cx, 940, '', 11)
    s.line([(cx, 780), (cx, 750)])
    s.box(cx, 722, W, 52, 'Top-N parents  (16 → 32 → 64)', 'head')
    s.line([(cx, 696), (cx, 670)])
    s.box(cx, 640, W, 58, 'Apply 46 biotransformation rules\n(1 or 2 steps; masses must sum to Δ)', 'graph')
    s.line([(cx, 611), (cx, 585)])
    s.box(cx, 560, W, 46, 'Candidate pool (median 10–744)', 'plain')
    s.line([(cx, 537), (cx, 511)])
    s.group(cx - W / 2 - 20, 335, W + 40, 176, '#82b366')
    s.text(cx, 355, 'Site score', 13)
    s.box(cx, 400, W - 20, 40, 'Fragment ions explain query peaks', 'ffn', fs=11)
    s.box(cx, 446, W - 20, 40, '× (1 + 3·shifted + 1·unshifted parent peaks)', 'ffn', fs=11)
    s.box(cx, 490, W - 20, 30, '+ z(parent cosine) + 0.3·z(log #parents)', 'ffn', fs=11)
    s.line([(cx, 335), (cx, 309)])
    s.box(cx, 282, W, 52, 'Ranked analogs (top 25)', 'head')
    s.line([(cx, 256), (cx, 230)])
    s.box(cx, 200, W, 58, 'Insert into v66ag list\n(tail k  or  gated top-k)', 'mask')
    rx = 820
    s.text(rx, 148, 'Alternatives tested', 13)
    alts = [(906, 'LightGBM parent ranker\n17 features, 2-fold\nR@16 0.648 → 0.668'),
            (640, '2-edit generation\nrecall +11 pts,\nMRR flat'),
            (560, 'SMILES GPT\nconstrained edits\n(pending)'),
            (446, 'FragX rerank\nMRR 0.386 → 0.367'),
            (200, 'Full replay:\nnp250 0.850 → 0.851\nvis400 0.627 → 0.627')]
    for y, t in alts:
        s.box(rx, y, 220, 74, t, 'gray', fs=11)
        s.line([(rx - 110, y), (cx + W / 2 + 26, y)], dash=True)
    s.crop(128, 1095)
    return s.render()


def bar_chart(rows, title, vmin=0.40, vmax=0.54, hl=None):
    """Horizontal bars, one hue; highlighted rows in a darker tone."""
    W, rh, lw = 900, 34, 360
    s = SVG(W, 60 + rh * len(rows) + 40)
    s.text(20, 24, title, 14, anchor='start')
    x0, x1 = lw, W - 70
    for v in (0.40, 0.45, 0.50, 0.55):
        if vmin <= v <= vmax:
            x = x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)
            s.line([(x, 46), (x, 50 + rh * len(rows))], arrow=False, color='#ddd', sw=1)
            s.text(x, 60 + rh * len(rows) + 6, f'{v:.2f}', 11, bold=False, color='#666')
    for i, (lab, v) in enumerate(rows):
        y = 56 + i * rh
        col = '#2f6f9f' if (hl and lab in hl) else '#9cc3df'
        x = x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)
        s.el.append(f'<rect x="{x0}" y="{y}" width="{max(x - x0, 1):.1f}" height="{rh - 10}" rx="3" fill="{col}"/>')
        s.text(x0 - 10, y + (rh - 10) / 2, lab, 12, anchor='end', bold=False)
        s.text(x + 8, y + (rh - 10) / 2, f'{v:.3f}', 12, anchor='start')
    return s.render()
