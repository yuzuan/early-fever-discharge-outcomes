"""Rebuild the local 20-imputation cache when the archived copy is unavailable."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    os.umask(0o077)
    scripts = Path(__file__).resolve().parent
    cache = scripts.parent / "cache"
    path = cache / "posthoc_imputed_m20.parquet"
    if path.exists():
        raise FileExistsError("A cache already exists. Keep the original and use a separate working copy.")
    spec = importlib.util.spec_from_file_location("fever_models", scripts / "02_models.py")
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    full = models.prep(pd.read_parquet(cache / "analysis.parquet"))
    d = full[full.has_functional_outcome.astype(bool)].reset_index(drop=True)
    d["functional_outcome"] = d.functional_outcome.astype(int)
    lo, hi = np.quantile(d.tmax, [0.01, 0.99])
    d["tmax_w"] = d.tmax.clip(lo, hi)
    d["poor_ge2"] = (d.functional_outcome >= 2).astype(int)
    if len(d) != 1928 or d.fever.sum() != 313 or not d.hadm_id.is_unique:
        raise ValueError("Check the cohort and outcome definitions before rebuilding the cache.")
    sets = models.impute(d, "functional_outcome", m=20, seed=models.SEED)
    if len(sets) != 20 or any(z[models.IMP].isna().any().any() for z in sets):
        raise ValueError("Incomplete imputations")
    completed = pd.concat([z.assign(_imp=i) for i, z in enumerate(sets, 1)], ignore_index=True)
    with path.open("xb") as output:
        completed.to_parquet(output, index=False)
    print("Created a private, regenerated imputation cache. Do not share it.")


if __name__ == "__main__":
    main()
