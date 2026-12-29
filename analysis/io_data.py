"""All paths are relative to the repository. Results are disposable."""
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'tables'
OUT = ROOT / 'results'

def load(name):
    path, = DATA.glob(name+'.csv*')
    return pd.read_csv(path, dtype={k:str for k in ('strain','isolate','outer_held','profile_id','field_id','file_id','purge_file_ids')},
                       float_precision='round_trip', low_memory=False)

def save(name, frame):
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT / (name+'.csv'), index=False)
    return frame

def check():
    table = pd.read_csv(ROOT/'data/inventory.csv')
    assert sorted(table.file) == sorted(p.name for p in DATA.glob('*.csv*'))
    for r in table.itertuples():
        with (DATA/r.file).open('rb') as fh:
            assert hashlib.file_digest(fh,'sha256').hexdigest()==r.sha256, r.file
    return len(table)
