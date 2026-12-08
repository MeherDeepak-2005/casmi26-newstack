"""Decode/patch/re-encode every embedded code layer of a v66ag-style notebook.

Layers: cell source -> b85(lzma) bodies guarded by a sha256 assert -> base64 JSON notebook
(FROZEN_B64 guarded by FROZEN_SHA256) -> per-file (sha, b85-lzma) payload tuples.
patch_notebook() applies fn(text)->text to every layer bottom-up and rewrites every guard hash.
"""
import base64, hashlib, json, lzma, re

B85 = re.compile(r"b85decode\(\s*'([^']+)'\s*\)")
PAY = re.compile(r"'([0-9a-f]{64})',\s*'(\{Wp48S[^']+)'")
B64NB = re.compile(r"'(eyJ[A-Za-z0-9+/=]{1000,})'")


def _lz(text):
    return base64.b85encode(lzma.compress(text.encode(), preset=9 | lzma.PRESET_EXTREME)).decode()


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def patch_text(text, fn, name='?', log=None):
    """Patch nested layers first, then this layer, keeping every embedded sha256 guard consistent."""
    # 1. b85(lzma) bodies; the wrapper asserts sha256(body) == '<hex>' right after.
    def b85_sub(m):
        old = lzma.decompress(base64.b85decode(m.group(1))).decode()
        new = patch_text(old, fn, name + '>b85', log)
        if new == old:
            return m.group(0)
        b85_sub.hashes.append((_sha(old), _sha(new)))
        return m.group(0).replace(m.group(1), _lz(new))
    b85_sub.hashes = []
    text = B85.sub(b85_sub, text)
    for old_h, new_h in b85_sub.hashes:
        assert text.count(old_h) >= 1, (name, 'body hash guard not found')
        text = text.replace(old_h, new_h)

    # 2. (sha, payload) tuples
    def pay_sub(m):
        old = lzma.decompress(base64.b85decode(m.group(2))).decode()
        assert _sha(old) == m.group(1) or hashlib.sha256(old.encode()).hexdigest() == m.group(1), (name, 'payload hash mismatch')
        new = patch_text(old, fn, name + '>pay', log)
        if new == old:
            return m.group(0)
        return f"'{_sha(new)}', '{_lz(new)}'"
    text = PAY.sub(pay_sub, text)

    # 3. base64 notebooks; FROZEN_SHA256 = sha256 of the decoded bytes
    def nb_sub(m):
        raw = base64.b64decode(m.group(1))
        nb = json.loads(raw)
        changed = False
        for j, c in enumerate(nb['cells']):
            src = ''.join(c['source'])
            new = patch_text(src, fn, f'{name}>nb.cell{j}', log)
            if new != src:
                c['source'] = new.splitlines(keepends=True)
                changed = True
        if not changed:
            return m.group(0)
        new_raw = json.dumps(nb, ensure_ascii=False).encode()
        nb_sub.hashes.append((hashlib.sha256(raw).hexdigest(), hashlib.sha256(new_raw).hexdigest()))
        return "'" + base64.b64encode(new_raw).decode() + "'"
    nb_sub.hashes = []
    text = B64NB.sub(nb_sub, text)
    for old_h, new_h in nb_sub.hashes:
        assert old_h in text, (name, 'notebook hash guard not found')
        text = text.replace(old_h, new_h)

    new = fn(text, name)
    if log is not None and new != text:
        log.append(name)
    return new


def iter_layers(nb):
    out = []
    def collect(text, name):
        out.append((name, text))
        return text
    for i, c in enumerate(nb['cells']):
        patch_text(''.join(c['source']), collect, f'cell{i:02d}')
    return out


def patch_notebook(nb, fn):
    log = []
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source'])
        new = patch_text(src, fn, f'cell{i:02d}', log)
        if new != src:
            c['source'] = new.splitlines(keepends=True)
    return log
