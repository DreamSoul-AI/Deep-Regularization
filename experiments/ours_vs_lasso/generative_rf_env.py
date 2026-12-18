"""Windows RF continuation. Load optree before the legacy NumPy DLLs."""
import optree  # noqa: F401
import generative_bench as b

assert b.MODE in ('select-rf','score-rf')
root = b.OUT
assert (root/'rf/fashion-MarkerMap-K-select.start').exists()
assert not list((root/'rf').glob('*-select.npz'))
b.OUT = root/'compat'
dest = b.OUT/'rf'
dest.mkdir(exist_ok=True,parents=True)
if b.MODE=='select-rf':
    fixed = (root/'rf/freeze.json').read_bytes()
    with (dest/'freeze.json').open('xb') as f:
        f.write(fixed)
    b.save(dest/'continuation.json',dict(reason='Windows optree import failure before first optimizer step',
            wrapper=b.hash_file(b.Path(__file__)),parent=b.hash_file(root/'rf/freeze.json')))
assert b.hash_file(dest/'freeze.json')==b.hash_file(root/'rf/freeze.json')
assert b.read(dest/'continuation.json')['wrapper']==b.hash_file(b.Path(__file__))
b.run()
