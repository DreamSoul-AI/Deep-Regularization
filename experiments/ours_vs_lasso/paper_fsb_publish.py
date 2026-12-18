"""Build the two editable FSB papers from audited folds without starting a fit."""
from pathlib import Path
import argparse
import hashlib
import tempfile
import zipfile
import re
import shutil
import subprocess
import fitz
import fsb_panel as p
import paper_benchmark_results as panels
from paper_fsb_figure import draw
from paper_fsb_widths import PAPER, OUT, build


def check_pdf(pdf, icml):
    with fitz.open(pdf) as doc:
        pages=[page.get_text() for page in doc]
        text='\n'.join(pages)
        assert not any(word in text for word in ('??','AUTHORERR','Title Suppressed','Undefined control sequence'))
        assert 'MarkerMap supervised' in text and 'ConcreteVAE' in text
        assert all('80.83' in text and v in text for v in ['60.90','17.64','93.06'])
        assert 'Real Datasets' in text and '3C.' in text and 'Flow minus all' in text
        assert 'Checkpoint choice' in text and 'Ablation coverage' not in text
        assert any('Added columns selected' in ' '.join(page.split()) and 'Flow minus all' in page
                   and 'Both tuned' in page for page in pages)
        assert all(text.index(key)<text.index('Conclusion') for key in
                   ['Real Datasets','Both tuned','Checkpoint choice','PQI thresholds','Unsupervised feature pretraining',
                    'Proposition 1.', 'Proposition 2.', 'Which training choices'])
        theory = text.index('3. Theory' if icml else '3\nTheory')
        method = text.index('4. Method' if icml else '4\nMethod')
        assert theory < text.index('Proposition 1.') < text.index('Proposition 2.') < method
        overview = text.index('Figure 1. Flow' if icml else 'Figure 1: Flow')
        assert text.index('Proposition 2.') < overview < text.index('Algorithm 1')
        assert text.index('Algorithm 1') < text.index('Figure 2. Recall') < text.index('Conclusion')
        if icml:
            assert 'Anonymous Authors' in pages[0] and 'Under review' in pages[0]
            assert 'Anonymous Authors'==doc.metadata['author']
            assert doc.metadata['title'] == 'Feature Selection by Conditional Flow Matching'
            assert 'github.com/diaoenmao' not in text
            for page in doc:
                assert not any('github.com/diaoenmao' in x.get('uri','') for x in page.get_links())
            table=next(i for i,v in enumerate(pages) if 'Table 1.' in v and 'Overall' in v)
            assert pages[table].count('CGDFS')>=2 and pages[table].count('MarkerMap supervised')==2
            assert 'Overall' in pages[table] and '80.83' in pages[table]
            assert pages[table].count('Generative')==2
            assert text.index('Conclusion') < text.index('Impact Statement') < text.index('References')
        return [(hashlib.sha256(page.get_pixmap().samples).hexdigest(),page.get_text()) for page in doc]


def compile_pdf(compiler,source,dest,cached):
    dest.mkdir()
    cmd=[compiler,'--keep-logs','-o',str(dest)]
    if cached:
        cmd.append('--only-cached')
    result=subprocess.run(cmd+[source.name],cwd=source.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(result.stdout.decode('utf8','replace')[-3000:])
    log=(dest/(source.stem+'.log')).read_text(encoding='utf8',errors='replace')
    errors=[s for s in log.splitlines() if any(k in s for k in (
        'Overfull','Float too large','Missing character','undefined references','Citation ',"undefined on input line",
        'There were undefined','Font shape','multiply defined'))]
    assert not errors,errors
    return dest/(source.stem+'.pdf')


def package(compiler,icml,tmp,cached):
    base=PAPER/'icml2027' if icml else PAPER
    main=base/('main.tex' if icml else 'feature-selection-abc.tex')
    title='feature-selection-icml2027' if icml else 'feature-selection-abc'
    source=main.read_text(encoding='utf8')
    # Full results draft. All result assets must precede the conclusion.
    results=source.split(r'\section{Results}',1)[1].split(r'\section{Conclusion}',1)
    assert len(results)==2
    assert r'\appendix' not in source and 'Ablation and component analysis' not in source
    assert results[0].count(r'\paperinput{')==source.count(r'\paperinput{')
    # The full-width method overview floats ahead of the Method heading in ICML.
    graphics = r'\\includegraphics\[[^\]]*\]\{([^}]+)\}'
    assert re.findall(graphics,source) == ['flow-method.pdf','recovery-families.pdf']
    assert re.findall(graphics,results[0]) == ['recovery-families.pdf']
    assets=[base/'assets'/(name+'.tex') for name in re.findall(r'\\paperinput\{([^}]+)\}',source)]
    assets+=[base/'assets'/name for name in re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}',source)]
    assert len(set(assets))==len(assets)
    if icml:
        assets+=[base/n for n in ('icml2027.sty','icml2027.bst','algorithm.sty','algorithmic.sty','fancyhdr.sty','references.bib')]
    orig=compile_pdf(compiler,main,tmp/'repo',cached)
    digests=check_pdf(orig,icml)
    zipped=tmp/(title+'-overleaf.zip')
    with zipfile.ZipFile(zipped,'w',zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(main,'main.tex')
        for f in assets:
            bundle.write(f,f.relative_to(base).as_posix())
    sandbox=tmp/'extracted'
    with zipfile.ZipFile(zipped) as bundle:
        assert bundle.testzip() is None
        bundle.extractall(sandbox)
    compiled=compile_pdf(compiler,sandbox/'main.tex',tmp/'roundtrip',cached)
    assert check_pdf(compiled,icml)==digests, 'extracted package differs'
    print(title,len(digests),'pages,',len(assets)+1,'source files, verified',flush=True)
    return [(orig,PAPER/(title+'.pdf')),(zipped,PAPER/zipped.name)]


def publish(archive,compiler,cached):
    build(archive,True)
    coverage=panels.build(PAPER/'assets')
    (PAPER/'baseline-coverage.csv').write_bytes(coverage.encode('utf8'))
    chart=PAPER/'assets/recovery-families.pdf'
    draw(OUT,chart)
    for path in [PAPER/'assets/flow-method.pdf', chart, *(PAPER/'assets').glob('combined-*.tex'), *(PAPER/'assets').glob('fsb-*.tex'),
                 *(PAPER/'assets').glob('panel-*.tex')]:
        shutil.copyfile(path,PAPER/'icml2027/assets'/path.name)
    source=(PAPER/'icml2027/main.tex').read_text(encoding='utf8')
    source=source.replace(r'\usepackage{icml2027}',
        '\\makeatletter\n\\def\\input@path{{icml2027/}}\n\\makeatother\n\\usepackage{icml2027}')
    source=source.replace(r'\bibliography{references}',r'\bibliography{icml2027/references}')
    source=source.replace(r'\bibliographystyle{icml2027}',r'\bibliographystyle{icml2027/icml2027}')
    (PAPER/'feature-selection.tex').write_text(source,encoding='utf8',newline='\n')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t)
        products=[]
        for name in ('icml','standard'):
            (tmp/name).mkdir()
            products+=package(compiler,name=='icml',tmp/name,cached)
        entry=compile_pdf(compiler,PAPER/'feature-selection.tex',tmp/'entry',cached)
        assert check_pdf(entry,True)==check_pdf(products[0][0],True)
        for alias in ('feature-selection.pdf','feature-selection-figure1-updated.pdf'):
            products.append((products[0][0],PAPER/alias))
        build(archive)
        summary=[]
        for src,dst in products:
            shutil.copyfile(src,dst)
            assert p.sha(dst)==p.sha(src)
            summary.append(p.sha(dst)+'  '+dst.name)
        (OUT/'paper.sha256').write_text('\n'.join(summary)+'\n',encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('--tectonic',default='tectonic')
    ap.add_argument('--cached',action='store_true')
    args=ap.parse_args()
    publish(args.archive,args.tectonic,args.cached)

