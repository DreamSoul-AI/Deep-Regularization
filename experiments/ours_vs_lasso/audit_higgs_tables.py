"""Match 12 datasets x 29 baseline settings in each pair of published tables."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import fitz
import numpy as np


ROOT = Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso/neurips23-higgs'
DATASETS = 'AL CH CO EY GE HE HI HO JA MI OT YE'.split()
NEUR_SHA = '7ae7eda16ef0ee0aaf99c9f0c3f9ce2aebc9473a385c5d1a379c1d70b546a36d'


def extract(doc, page, source, offset):
    """Parse published decimals by model and percentage. Never assume matching row order."""
    text = doc[page-1].get_text(sort=True)
    assert ' '.join(DATASETS) in ' '.join(text.split())
    is_neur = page < 10
    percentage, result, native = 50, {}, {}
    for line in text.splitlines():
        nums = list(re.finditer(r'-?\d+\.\d+', line))
        if len(nums) < 10:
            continue
        assert len(nums) == 12 + int(is_neur), line
        name = ' '.join(line[:nums[0].start()].split())
        if is_neur:
            percentage = int(name[:2])
            name = name[2:].strip()
        else:
            name = name.removeprefix('50 ').removeprefix('75 ').removeprefix('Ours: ')
        assert percentage in (50, 75)
        values = [float(n[0]) for n in nums[:12]]
        assert source[name][offset + int(percentage == 75)] == values[DATASETS.index('HI')]
        if name == 'LassoFlexNet':
            native[percentage] = values[6]
            percentage = 75
            continue
        key = (percentage, name)
        assert key not in result
        result[key] = values
    assert len(result) == 29 and len(native) == (0 if is_neur else 2)
    return result


def audit(neur, icml):
    refs = json.loads((ROOT / 'published.json').read_text(encoding='utf-8'))
    hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in (neur, icml)]
    assert hashes == [NEUR_SHA, refs['icml26']['pdf_sha256']]
    tables = {}
    for key, path in [('neurips23', neur), ('icml26', icml)]:
        paper = refs[key]
        with fitz.open(path) as doc:
            for i, (table, pg) in enumerate(zip(paper['tables'], paper['pages'])):
                tables[table] = extract(doc, pg, paper['values'], i*2)
    out = dict(pdf_sha256=hashes, datasets=DATASETS, matches={})
    for target in (7, 8):
        for origin in (1, 2, 3):
            assert tables[origin].keys() == tables[target].keys()
            keys = sorted(tables[origin])
            a = np.asarray([tables[origin][k] for k in keys])
            b = np.asarray([tables[target][k] for k in keys])
            equal = a == b
            row = dict(total=int(equal.sum()), cells=int(equal.size),
                       identical_rows=int(equal.all(axis=1).sum()),
                       by_dataset=dict(zip(DATASETS, equal.sum(axis=0).tolist())),
                       by_setting={f'{p} {m}': int(eq.sum()) for (p, m), eq in zip(keys, equal)})
            print(target, origin, row['total'], 'of', row['cells'], 'HI', row['by_dataset']['HI'])
            out['matches'][f'ICML{target}-NeurIPS{origin}'] = row
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--neur', type=Path, default=Path('.tmp/claim-neurips23.pdf'))
    ap.add_argument('--icml', type=Path, default=Path('.tmp/neurips23-lui26a.pdf'))
    args = ap.parse_args()
    audit_path = ROOT / 'claims' / 'table-audit.json'
    audit_path.parent.mkdir(exist_ok=True, parents=True)
    audit_path.write_text(json.dumps(audit(args.neur, args.icml), indent=2), encoding='utf-8')
