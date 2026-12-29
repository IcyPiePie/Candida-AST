"""Execute a named analysis, all analyses, or optional serial model refits."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[variable]='1'
import sys
from analysis.io_data import check
from analysis.panels import TASKS

if __name__=='__main__':
    jobs={f.__name__:f for f in TASKS}
    print('Verified CSV files',check(),flush=True)
    if sys.argv[1:]==['refit']:
        from analysis.refit import all_fits
        result=all_fits().groupby('method')[['n','matched']].sum()
        print(result)
        assert (result.n==result.matched).all() and result.n.sum()==2492
    else:
        for name in (sys.argv[1:] or jobs):
            if name not in jobs:
                raise SystemExit('Choose one of '+', '.join(jobs)+' or refit')
            result=jobs[name]()
            print(name,'OK',len(result),flush=True)
