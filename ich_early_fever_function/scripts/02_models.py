#!/usr/bin/env python3
"""Fit the primary model, check proportional odds and examine secondary outcomes,
effect modification, secondary exposures and sensitivity analyses S1-S10 using _model_utils. Fit eICU models
with hospital clustering using 04_eicu_replication.fit_cluster_logistic. Save only summaries in results/02_models.json."""
import importlib.util, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
warnings.filterwarnings('ignore')

P = Path(__file__).resolve().parents[1]
SHARED_SCRIPTS = P.parent / 'shared_utils/scripts'
sys.path.insert(0, str(SHARED_SCRIPTS))
import _model_utils as U  # noqa: E402
spec = importlib.util.spec_from_file_location('eicu_utils', SHARED_SCRIPTS / '04_eicu_replication.py'); EICU_UTILS = importlib.util.module_from_spec(spec); spec.loader.exec_module(EICU_UTILS)

FAST = '--fast' in sys.argv
M, SEED = (3 if FAST else 20), 20260925
IMP = ['log_inr_first', 'platelets_first', 'log_creatinine_first', 'log_glucose']


def prep(frame):
    d = U.prepare_frame(frame)
    g = pd.to_numeric(d.admission_glucose_mgdl, errors='coerce'); d['log_glucose'] = np.log(g.where(g > 0))
    d['traumatic_any'] = d.disease_type_cat.isin(['traumatic', 'both']).astype(float)
    d['intubated'] = d.gcs_intubated_cat.eq('yes').astype(float)
    for lv, nm in [('37.5-38.2', 't375'), ('38.3-38.9', 't383'), ('>=39.0', 't390')]: d[nm] = (d.temp_cat == lv).astype(float)
    d['burden12'] = (d.fever_burden == '1-2').astype(float); d['burden3'] = (d.fever_burden == '>=3').astype(float)
    return d


def cat_dummies(d):
    out = {}
    for col, levels in U.CATEGORY_LEVELS.items():
        v = d[col].astype(str)
        for lv in levels[1:]: out[f'{col}__{U._safe_name(lv)}'] = v.eq(lv).to_numpy(float)
    return out


def impute(d, outcome_col, exposure_col='fever', m=M, seed=SEED):
    pred = pd.DataFrame({'age': d.age.astype(float), 'exposure': d[exposure_col].astype(float), 'outcome': d[outcome_col].astype(float),
                         'log_n_temp': d.log_n_temp.astype(float), **cat_dummies(d)}, index=d.index)
    mat = pd.concat([d[IMP].astype(float), pred], axis=1)
    v = mat.to_numpy(float); ctr = np.nanmean(v, 0); sc = np.nanstd(v, 0); sc[~np.isfinite(sc) | (sc < 1e-12)] = 1.0
    mins = np.full(mat.shape[1], -np.inf); k = mat.columns.get_loc('platelets_first'); mins[k] = (0 - ctr[k]) / sc[k]
    outs = []
    for i in range(m):
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=20, tol=1e-3, sample_posterior=True, random_state=seed + i,
                               initial_strategy='median', skip_complete=True, min_value=mins)
        full = pd.DataFrame(imp.fit_transform((v - ctr) / sc) * sc + ctr, columns=mat.columns, index=d.index)
        z = d.copy()
        for c in IMP: z[c] = full[c]
        outs.append(z.reset_index(drop=True))
    return outs


def design(d, knots, exposures, *, n_temp=True, extra_bin=(), interaction=None):
    cols = {e: d[e].to_numpy(float) for e in exposures}
    age = d.age.to_numpy(float)
    cont = {'age_linear_z': age, 'age_rcs_z': U.rcs_nonlinear(age, knots), 'log_inr_first_z': d.log_inr_first.to_numpy(float),
            'platelets_first_z': d.platelets_first.to_numpy(float), 'log_creatinine_first_z': d.log_creatinine_first.to_numpy(float),
            'log_glucose_z': d.log_glucose.to_numpy(float)}
    if n_temp: cont['log_n_temp_z'] = d.log_n_temp.to_numpy(float)
    for nm, vals in cont.items():
        s = U._standardize(vals, nm)
        if s is not None: cols[nm] = s
    cols.update(cat_dummies(d))
    for b in extra_bin: cols[b] = pd.to_numeric(d[b]).to_numpy(float)
    if interaction == 'traumatic': cols['fever_x_traumatic'] = d.fever.to_numpy(float) * d.traumatic_any.to_numpy(float)
    if interaction == 'intubated': cols['fever_x_intubated'] = d.fever.to_numpy(float) * d.intubated.to_numpy(float)
    X = pd.DataFrame(cols, index=d.index)
    # Ordinal cutpoints act as intercepts. Drop redundant indicators when they sum to one in a subgroup.
    return U._rank_filter_with_intercept(X)


def po(imps, knots, exposures, term, **kw):
    fits = [U.fit_ordered(z, 'functional_outcome', design(z, knots, exposures, **kw)) for z in imps]
    return U.pool_parameter(fits, term), fits


def logit(imps, knots, outcome, exposures, term, **kw):
    fits = [U.fit_logistic(z[outcome].astype(float), design(z, knots, exposures, **kw)) for z in imps]
    return U.pool_parameter(fits, term)


def brant(imps, knots):
    est, cov, cut_est, cut_var = [], [], {c: [] for c in (1, 2, 3, 4)}, {c: [] for c in (1, 2, 3, 4)}
    for z in imps:
        X = design(z, knots, ['fever']); y = z.functional_outcome.astype(int).to_numpy(); b, infl = [], []
        for c in (1, 2, 3, 4):
            f = U.fit_logistic((y >= c).astype(float), X); i = f['names'].index('fever')
            b.append(f['params'][i]); infl.append(f['scores'] @ f['bread_inv'][:, i])
            cut_est[c].append(f['params'][i]); cut_var[c].append(f['cov'][i, i])
        est.append(np.array(b)); cov.append(np.array([[np.sum(infl[a] * infl[bb]) for bb in range(4)] for a in range(4)]))
    mean, tot = U.rubin_matrix(est, cov)
    C = np.array([[1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1]], float); dlt = C @ mean; V = C @ tot @ C.T
    stat = float(dlt @ np.linalg.inv(V) @ dlt)
    from scipy.stats import chi2
    return dict(chi2=stat, df=3, p=float(chi2.sf(stat, 3)), cutpoints={f'>={c}' if c < 4 else '=4': U.rubin_pool(cut_est[c], cut_var[c]) for c in (1, 2, 3, 4)})


def interaction(imps, knots, kind, var):
    fits = [U.fit_ordered(z, 'functional_outcome', design(z, knots, ['fever'], interaction=kind)) for z in imps]
    term = f'fever_x_{kind}'
    return dict(p_interaction=U.pool_parameter(fits, term)['p'], level0=U.pool_parameter(fits, 'fever'),
                level1=U.pool_linear_combination(fits, {'fever': 1.0, term: 1.0}),
                n0=int((imps[0][var] == 0).sum()), n1=int((imps[0][var] == 1).sum()))


def eicu(E):
    d = E.copy()
    d['sex_cat'] = d.gender.astype('string').str.lower().map({'female': 'F', 'male': 'M'}).fillna('missing')
    d['gcs_motor_cat'] = d.motor.map(EICU_UTILS.motor_category)
    d['intubated_cat'] = np.where(pd.to_numeric(d.intubated, errors='coerce').eq(1), 'yes', 'no_or_missing')
    d['diabetes_cat'] = np.where(d.diabetes.astype(bool), 'yes', 'no')
    for src, dst in [('inr_first', 'log_inr_first'), ('creatinine_first', 'log_creatinine_first'), ('glucose_mgdl', 'log_glucose')]:
        x = pd.to_numeric(d[src], errors='coerce'); d[dst] = np.log(x.where(x > 0))
    d['platelets_first'] = pd.to_numeric(d.platelets_first, errors='coerce').mask(lambda s: s < 0)
    levels = {'sex_cat': ['F', 'M', 'missing'], 'disease_type_cat': ['spontaneous', 'traumatic', 'both'],
              'gcs_motor_cat': ['6', '4-5', '1-3', 'missing'], 'intubated_cat': ['no_or_missing', 'yes'], 'diabetes_cat': ['no', 'yes']}
    dums = {f'{c}__{lv}': d[c].astype(str).eq(lv).to_numpy(float) for c, lvs in levels.items() for lv in lvs[1:]}
    knots = U.rcs_knots(d.age_numeric)
    res = {}
    for outcome in ['in_hospital_mortality', 'discharge_home']:
        z0 = d[d[outcome].notna()].reset_index(drop=True); dz = {k: v[d[outcome].notna().to_numpy()] for k, v in dums.items()}
        pred = pd.DataFrame({'age': z0.age_numeric, 'exposure': z0.fever, 'outcome': z0[outcome], 'log_n_temp': z0.log_n_temp, **dz})
        mat = pd.concat([z0[IMP].astype(float), pred.astype(float)], axis=1); v = mat.to_numpy(float)
        ctr = np.nanmean(v, 0); sc = np.nanstd(v, 0); sc[~np.isfinite(sc) | (sc < 1e-12)] = 1.0
        mins = np.full(mat.shape[1], -np.inf); k = mat.columns.get_loc('platelets_first'); mins[k] = (0 - ctr[k]) / sc[k]
        fits = []
        for i in range(M):
            imp = IterativeImputer(estimator=BayesianRidge(), max_iter=20, tol=1e-3, sample_posterior=True, random_state=SEED + i, initial_strategy='median', skip_complete=True, min_value=mins)
            full = pd.DataFrame(imp.fit_transform((v - ctr) / sc) * sc + ctr, columns=mat.columns)
            age = z0.age_numeric.to_numpy(float)
            cols = {'fever': z0.fever.to_numpy(float), 'age_linear_z': U._standardize(age, 'a'), 'age_rcs_z': U._standardize(U.rcs_nonlinear(age, knots), 'r'),
                    **{f'{c}_z': U._standardize(full[c].to_numpy(float), c) for c in IMP}, 'log_n_temp_z': U._standardize(z0.log_n_temp.to_numpy(float), 'n'), **dz}
            X = pd.DataFrame({k: v2 for k, v2 in cols.items() if v2 is not None})
            fits.append(EICU_UTILS.fit_cluster_logistic(z0[outcome].astype(float), X, z0.hospitalid))
        res[outcome] = U.pool_parameter(fits, 'fever') | dict(n=len(z0), events=int(z0[outcome].sum()), hospitals=int(z0.hospitalid.nunique()),
                                                               fever_n=int(z0.fever.sum()))
    return res


def main():
    t0 = time.time()
    full = prep(pd.read_parquet(P / 'cache/analysis.parquet'))
    d = full[full.has_functional_outcome.astype(bool)].reset_index(drop=True)
    d['functional_outcome'] = d.functional_outcome.astype(int)
    lo, hi = np.quantile(d.tmax, [0.01, 0.99]); d['tmax_w'] = d.tmax.clip(lo, hi)
    knots = U.rcs_knots(d.age)
    out = {'protocol': 'Analysis plan finalized on 2026-09-25. See the Methods and Supplementary Methods.', 'fast_mode': FAST, 'settings': dict(m=M, seed=SEED)}
    out['sample'] = dict(n=len(d), fever=int(d.fever.sum()), outcome_by_fever={str(k): {str(a): int(b) for a, b in v.items()}
                         for k, v in d.groupby('fever').functional_outcome.value_counts().unstack(fill_value=0).to_dict('index').items()})
    imps = impute(d, 'functional_outcome')
    print('Imputation complete', f'{time.time() - t0:.0f}s', flush=True)
    unadj = U.fit_ordered(d, 'functional_outcome', pd.DataFrame({'fever': d.fever.astype(float)}))
    i = unadj['names'].index('fever'); out['unadjusted_cor'] = dict(or_=float(np.exp(unadj['params'][i])), se=float(np.sqrt(unadj['cov'][i, i])))
    prim, fits = po(imps, knots, ['fever'], 'fever'); out['primary'] = prim
    out['brant'] = brant(imps, knots)
    out['e_value'] = U.e_value_from_or(prim)
    print('Primary analysis complete', round(prim['or'], 3), prim['ci95'], f'{time.time() - t0:.0f}s', flush=True)
    # Secondary outcomes
    sec = {}
    for oc, cond in [('in_hospital_mortality', None), ('discharge_home', 'dh'), ('discharge_confusion', 'dc')]:
        # Exclude survivors with missing destinations because the upstream table codes discharge_home as zero for them.
        keep = ~(d.discharge_location.isna() & (d.hospital_expire_flag == 0)) if oc == 'discharge_home' else d[oc].notna()
        z = d if cond is None else d[keep].reset_index(drop=True)
        zi = imps if cond is None else impute(z, oc)
        sec[oc] = logit(zi, knots, oc, ['fever'], 'fever') | dict(n=len(z), events=int(pd.to_numeric(z[oc]).sum()))
    out['secondary_outcomes'] = sec
    out['effect_modification'] = {'traumatic': interaction(imps, knots, 'traumatic', 'traumatic_any'), 'intubated': interaction(imps, knots, 'intubated', 'intubated')}
    # Secondary exposures
    out['secondary_exposures'] = {'tmax_per_1C': po(imps, knots, ['tmax_w'], 'tmax_w')[0],
                                  'temp_cat': {nm: U.pool_parameter([U.fit_ordered(z, 'functional_outcome', design(z, knots, ['t375', 't383', 't390'])) for z in imps], nm) for nm in ['t375', 't383', 't390']},
                                  'burden': {nm: U.pool_parameter([U.fit_ordered(z, 'functional_outcome', design(z, knots, ['burden12', 'burden3'])) for z in imps], nm) for nm in ['burden12', 'burden3']}}
    print('Secondary analyses complete', f'{time.time() - t0:.0f}s', flush=True)
    # Sensitivity analyses
    S = {}
    S['S1_add_mv_surgery'] = po(imps, knots, ['fever'], 'fever', extra_bin=('mechanical_ventilation_t0_48h', 'neurosurgery_day0_1'))[0]
    nc = d[d.pos_culture == 0].reset_index(drop=True)
    S['S2_exclude_pos_culture'] = po(impute(nc, 'functional_outcome'), U.rcs_knots(nc.age), ['fever'], 'fever')[0] | dict(n=len(nc), fever=int(nc.fever.sum()))
    S['S3_adjust_pos_culture'] = po(imps, knots, ['fever'], 'fever', extra_bin=('pos_culture',))[0]
    ncl = d[d.cooling == 0].reset_index(drop=True)
    S['S4_exclude_cooling'] = po(impute(ncl, 'functional_outcome'), U.rcs_knots(ncl.age), ['fever'], 'fever')[0] | dict(n=len(ncl), fever=int(ncl.fever.sum()))
    S['S5_threshold_38_0'] = po(imps, knots, ['fever_380'], 'fever_380')[0]; S['S5_threshold_38_5'] = po(imps, knots, ['fever_385'], 'fever_385')[0]
    S['S6_first_24h'] = po(imps, knots, ['fever_24h'], 'fever_24h')[0] | dict(fever_24h=int(d.fever_24h.sum()))
    for nm, mask in [('S7_spontaneous_only', d.traumatic_any == 0), ('S7_traumatic_only', d.traumatic_any == 1)]:
        z = d[mask].reset_index(drop=True); S[nm] = po(impute(z, 'functional_outcome'), U.rcs_knots(z.age), ['fever'], 'fever')[0] | dict(n=len(z), fever=int(z.fever.sum()))
    # S8. Estimate the probability of observing the outcome in all 2,224 admissions for inverse probability weighting.
    fa = full.reset_index(drop=True); fa['has_out'] = fa.has_functional_outcome.astype(float)
    fits, wmax = [], []
    for z in impute(fa, 'has_out'):
        X = design(z, U.rcs_knots(fa.age), ['fever']); f = U.fit_logistic(z.has_out, X)
        pr = f['probability']; keep = z.has_out.to_numpy() == 1
        w = 1 / pr[keep]; wmax.append(float(w.max()))
        zz = z[keep].reset_index(drop=True); zz['functional_outcome'] = zz.functional_outcome.astype(int)
        fits.append(U.fit_weighted_ordered(zz, 'functional_outcome', design(zz, knots, ['fever']), w))
    S['S8_ipw_outcome_availability'] = U.pool_parameter(fits, 'fever') | dict(max_weight=max(wmax), n_cohort=len(fa))
    S['S9_no_temperature_count'] = po(imps, knots, ['fever'], 'fever', n_temp=False)[0]
    S['S10_e_value'] = out['e_value']
    out['sensitivity'] = S
    print('Sensitivity analyses complete', f'{time.time() - t0:.0f}s', flush=True)
    out['eicu'] = eicu(pd.read_parquet(P / 'cache/eicu_analysis.parquet'))
    out['runtime_s'] = time.time() - t0
    name = '02_models_fast.json' if FAST else '02_models.json'
    U.write_json(P / 'results' / name, out)
    print('Saved', name, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
