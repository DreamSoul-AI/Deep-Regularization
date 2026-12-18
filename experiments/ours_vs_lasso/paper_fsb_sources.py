"""Verify literature transcriptions using the two original PDFs (NeurIPS, ICML)."""
import argparse
import hashlib
from pathlib import Path
import re

import fitz


ASSETS = Path(__file__).resolve().parents[2]/'docs/ours-vs-lasso/paper/assets'
PAPERS = ('7ae7eda16ef0ee0aaf99c9f0c3f9ce2aebc9473a385c5d1a379c1d70b546a36d',
          '727a7dddb6317f2e3afbfb24d5c0e29b1633a7349995aee642c4b8f7bc86700b')


def neurips(doc):
    for page in (6,7,8):
        words=doc[page].get_text('words')
        rows=[]
        last=-100
        for w in words:
            if w[4] not in ('MLP','FT') or w[1]<last+1:
                continue
            vals=[v[4] for v in sorted(words) if abs(v[1]-w[1])<1.5]
            if len(vals)<14 or '+' not in vals or not vals[-1][0].isdigit():
                continue
            method=re.sub('^(50|75) ', '', ' '.join(vals[:-13]))
            rows.append((method,vals[-13:-1]))
            last=w[1]
        assert len(rows)==29
        yield dict(rows[:10]+rows[19:]),dict(rows[10:19])


def icml(doc):
    # The pinned PDF exposes each table cell on a separate line. The four
    # offsets begin Table 7 at 50% and 75%, then Table 8 at 50% and 75%.
    q='\f'.join(page.get_text() for page in doc).split('\n')
    for start,n in [(1812,21),(2086,10),(2254,21),(2527,10)]:
        result={q[i].replace('Ours: ',''):q[i+1:i+13] for i in range(start,start+n*13,13)}
        assert len(result)==n and 'No FS + MLP' in result
        yield result


def read_table(stem):
    output={}
    for line in (ASSETS/f'fsb-published-{stem}.tex').read_text(encoding='utf8').splitlines():
        if line.startswith(r'\multicolumn'):
            article='N' if 'Cherepanova' in line else 'L'
            suffix=' + MLP' if 'MLP /' in line else (' + FT' if 'FT-Transformer /' in line else '')
        if ' & ' not in line or line.startswith('Pipeline'):
            continue
        name,*values=line[:-2].split(' & ')
        key=(article,name+suffix)
        assert key not in output
        output[key]=values
    assert len(output)==41
    return output


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('neurips',type=Path)
    ap.add_argument('icml',type=Path)
    args=ap.parse_args()
    for path,sha in zip((args.neurips,args.icml),PAPERS):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    with fitz.open(args.neurips) as n, fitz.open(args.icml) as l:
        batches={'N':sum(neurips(n),()),'L':tuple(icml(l))}
    multi,hi=read_table('multi'),read_table('hi')
    assert hi.keys()==multi.keys()
    numeric=0
    for key,vals in multi.items():
        source,method=key
        panels=batches[source]
        values=panels[0][method]
        expected=[f'{100*float(values[j]):.1f}' for j in (3,4,5,8,10,0,2)]
        assert vals[:-1]==expected,(key,vals,expected)
        assert abs(float(vals[-1])-sum(map(float,expected))/7)<0.00501
        actual=[d[method][6] if method in d else '---' for d in panels]
        expected_hi=actual+['---']*2 if source=='N' else actual[:2]+['---']*4+actual[2:]
        assert expected_hi==hi[key],(key,expected_hi,hi[key])
        numeric+=sum(v!='---' for v in actual)
    assert numeric==149
    print('Verified 287 multiclass scores, 41 row means and 149 HI scores from the original PDFs.')


if __name__=='__main__':
    main()
