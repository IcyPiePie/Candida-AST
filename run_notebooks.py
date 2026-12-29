"""Execute notebooks in separate local kernels, one at a time."""
from pathlib import Path
import sys
import os
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from analysis.io_data import ROOT, OUT, check

def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    print('Verified tables', check(), flush=True)
    paths = sorted(ROOT.glob('[0-9][0-9]_*.ipynb'))
    missing = set(sys.argv[1:]) - {p.name[:2] for p in paths}
    if missing or not paths:
        raise SystemExit('Use notebook numbers 00 to 09 or omit the numbers to run all notebooks.')
    dest = OUT / 'executed'
    dest.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_MAX_THREADS']:
        env[key]='1'
    for path in paths:
        if sys.argv[1:] and path.name[:2] not in sys.argv[1:]:
            continue
        book = nbformat.read(path,as_version=4)
        nbformat.validate(book)
        manager = KernelManager(kernel_name='python3')
        manager.kernel_spec.argv[0] = sys.executable
        client = NotebookClient(book,km=manager,timeout=300,resources={'metadata':{'path':str(path.parent)}})
        print(path.name,flush=True)
        try:
            client.execute(env=env)
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        n = sum('image/png' in item.get('data',{}) for c in book.cells for item in c.get('outputs',[]))
        assert n and all(c.execution_count for c in book.cells if c.cell_type=='code')
        nbformat.write(book,dest/path.name)
        print('OK',n,'panels or groups',flush=True)

if __name__=='__main__':
    main()
