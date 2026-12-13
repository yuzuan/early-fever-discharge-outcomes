from pathlib import Path
import os,sys,importlib.util,json,warnings
import pandas as pd, numpy as np,duckdb
os.umask(0o077)
V=Path(__file__).resolve().parent
P=V.parent
C=P/'cache'/V.name
O=V/'out'
C.mkdir(exist_ok=True,parents=True)
O.mkdir(exist_ok=True)
M = Path(os.environ.get("FEVER_MIMIC_TABLES", P / "private" / "mimic")).expanduser().resolve()
E = Path(os.environ.get("FEVER_EICU_TABLES", P / "private" / "eicu")).expanduser().resolve()
NOTE = Path(os.environ.get("FEVER_NOTE_DIR", P / "private" / "notes")).expanduser().resolve()
SHARED_CACHE=P.parent/'shared_utils/cache'
def load(f):
 s=importlib.util.spec_from_file_location('study',P/'scripts'/f);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def db():
 c=duckdb.connect();c.execute("set threads=4;set memory_limit='3GB'");return c
def get_main():
 a=pd.read_parquet(P/'cache/analysis.parquet')
 return a,a[a.has_functional_outcome.eq(1)].reset_index(drop=True)
def save(data,name):
 pd.DataFrame(data).to_csv(O/(name+'.csv'),index=False)
