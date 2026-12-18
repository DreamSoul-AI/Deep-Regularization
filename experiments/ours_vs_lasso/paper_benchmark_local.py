"""Apply the five confirmed interruption labels to the verified Dec 18 snapshot, locally."""
import csv
import io
import json
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import fitz
import numpy as np
from paper_benchmark_refresh import (PAPER, FOLDER, SHA, br, clock, hashes, managed,
                                     panels, products, update)


def labels(path, first):
    original = fitz.open(path)
    copy = fitz.open(path)
    # Use the existing embedded font. Half the advance difference keeps I centered.
    replacement = b"[-111.5(I)]TJ" if first==13 else b"[-170(I)]TJ"
    for n,anchors in enumerate(((b"87.782",b"(3/9)"),(b"0.7873",b"0.7863",b"0.7720"))):
        page = copy[first+n]
        stream = page.read_contents()
        for anchor in anchors:
            k = stream.index(anchor)
            j = stream.index(b"[(P)]TJ",k)
            assert j-k < 95
            stream = stream[:j]+replacement+stream[j+len(b"[(P)]TJ"):]
        ref, = page.get_contents()
        copy.update_stream(ref,stream)
    output = copy.tobytes(deflate=True)
    with fitz.open(stream=output,filetype="pdf") as check:
        assert len(check)==len(original)
        for i, p in enumerate(check):
            prev=original[i]
            if i not in (first, first+1):
                assert prev.read_contents()==p.read_contents()
                continue
            a,b = prev.get_text("words"),p.get_text("words")
            assert len(a)==len(b)
            diffs = [(x,y) for x,y in zip(a,b) if x[4]!=y[4]]
            assert len(diffs)==(2 if i==first else 3)
            pixels = [np.frombuffer(q.get_pixmap().samples,dtype=np.uint8).reshape(792,612,3) for q in (p,prev)]
            mask = np.any(pixels[0]!=pixels[1],axis=2)
            for x,y in diffs:
                assert (x[4],y[4])==("P","I") and abs(x[0]+x[2]-y[0]-y[2])<.06
                region=mask[int(x[1])-1:int(x[3])+2,int(x[0])-1:int(x[2])+2]
                assert region.any()
                region[:]=False
            assert not mask.any()
        print(path.name,"5 interruption labels corrected, all other content checked")
    return output


def publish():
    before=hashes(PAPER)
    with tempfile.TemporaryDirectory() as temp:
        stage=Path(temp)/"paper"
        shutil.copytree(PAPER,stage)
        data=br.build(stage/"assets").encode("utf8")
        assert data==(FOLDER/"coverage.csv").read_bytes()
        parse=lambda b:list(csv.DictReader(io.StringIO(b.decode("utf8"))))
        rows=parse(data)
        counts=Counter(row["status"] for row in rows)
        assert counts==dict(OK=76,I=27,P=61,X=1,M=4)
        changes=[(a,b) for a,b in zip(parse((PAPER/"baseline-coverage.csv").read_bytes()), rows) if a!=b]
        assert all(a["status"]=="P" and dict(a,status="I")==b for a,b in changes)
        assert {(a["dataset"],a["method"]) for a,b in changes}=={
          ("arcene","CGDFS"),("dexter","ConcreteVAE"),("higgs-corrupted_feats-75","GlobalGate"),
          ("higgs-secondorder_feats-75","MarkerMap"),("higgs-secondorder_feats-75","MM-U")}
        (stage/"baseline-coverage.csv").write_bytes(data)
        for rel in panels:
            if rel.parts[0]=="icml2027":
                shutil.copyfile(stage/"assets"/rel.name,stage/rel)
        for key in ("icml2027","abc"):
            package="feature-selection-"+key+"-overleaf.zip"
            with zipfile.ZipFile(PAPER/package) as old, zipfile.ZipFile(stage/package,"w") as new:
                assert old.testzip() is None
                for entry in old.infolist():
                    rel=Path(entry.filename)
                    if rel in panels:
                        assert old.read(entry)==(PAPER/rel).read_bytes()
                        content=(stage/rel).read_bytes()
                    else:
                        content=old.read(entry)
                    new.writestr(entry,content)
            with zipfile.ZipFile(stage/package) as z:
                assert z.testzip() is None
                assert all(z.read("assets/"+a.name)==(stage/a).read_bytes() for a in panels)
        a=labels(PAPER/"feature-selection.pdf",13)
        b=labels(PAPER/"feature-selection-abc.pdf",16)
        for rel in products:
            if rel.suffix==".pdf":
                (stage/rel).write_bytes(b if "abc" in rel.name else a)
        assert hashes(PAPER)==before
        for rel in sorted(managed):
            if br.sha(stage/rel)!=before[rel]:
                update(PAPER/rel,(stage/rel).read_bytes())
        update(SHA, "".join(br.sha(PAPER/rel)+"  "+rel.name+"\n" for rel in products).encode("utf8"))
        after=hashes(PAPER)
        assert all(after[rel]==br.sha(stage/rel) for rel in managed)
        assert all(after[rel]==value for rel,value in before.items() if rel not in managed)
        receipt=dict(time=clock(time.time()),target=str(PAPER),counts=counts,
            action="5 P to I labels only, local PDF text correction and TeX package update",
            hashes={str(rel):after[rel] for rel in sorted(managed)})
        update(FOLDER/"publication.json",json.dumps(receipt,indent=2).encode("utf8"))
        print(counts)


if __name__=="__main__":
    publish()
