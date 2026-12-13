#!/usr/bin/env python3
"""Build the 48-hour fever cohorts from the preprocessed MIMIC-IV and eICU-CRD tables.
Read MIMIC-IV and eICU without modification. Store individual records in cache/ and aggregate checks in results/01_build_qc.json."""
import json
import os
from pathlib import Path
import numpy as np, pandas as pd, duckdb

P = Path(__file__).resolve().parents[1]
os.umask(0o077)
M = Path(os.environ.get("FEVER_MIMIC_TABLES", P / "private" / "mimic")).expanduser().resolve()
E = Path(os.environ.get("FEVER_EICU_TABLES", P / "private" / "eicu")).expanduser().resolve()
SHARED_CACHE = P.parent / 'shared_utils/cache'
COOL = (224106, 225052, 227627, 227628, 227632, 227634)
q = {'assertions': [], 'flow': {}}


def check(name, ok): q['assertions'].append({'name': name, 'passed': bool(ok)})


def main():
    (P / 'cache').mkdir(exist_ok=True); (P / 'results').mkdir(exist_ok=True)
    c = duckdb.connect(); c.execute('SET threads=8')
    base = pd.read_parquet(SHARED_CACHE / 'analysis.parquet')
    check('base_hadm_unique', base.hadm_id.is_unique)
    q['flow']['Initial cohort'] = len(base)
    t48 = base.t0 + pd.Timedelta(hours=48)
    lm = base[(base.deathtime.isna() | (base.deathtime > t48)) & (base.dischtime > t48)].copy()
    q['flow']['Alive and in hospital at 48 hours'] = len(lm)
    c.register('b', lm[['hadm_id', 't0']])
    temp = c.execute(f"""SELECT b.hadm_id, date_diff('second', b.t0, ch.charttime)/3600.0 h,
        CASE WHEN ch.itemid=223761 THEN (ch.valuenum-32)*5/9 ELSE ch.valuenum END tc
      FROM b JOIN read_parquet('{M / 'icu/chartevents.parquet'}') ch ON ch.hadm_id=b.hadm_id
      WHERE ch.itemid IN (223761,223762) AND ch.charttime BETWEEN b.t0 AND b.t0 + INTERVAL 48 HOUR""").df()
    q['temperature_rows_raw'] = len(temp)
    temp = temp[(temp.tc >= 32) & (temp.tc <= 43)]
    q['temperature_rows_valid'] = len(temp)
    g = temp.groupby('hadm_id')
    agg = pd.DataFrame({'tmax': g.tc.max(), 'n_temp': g.tc.size(),
                        'tmax_24h': temp[temp.h <= 24].groupby('hadm_id').tc.max(),
                        'fever_hours': temp[temp.tc >= 38.3].assign(hr=lambda x: np.floor(x.h)).groupby('hadm_id').hr.nunique()})
    lm = lm.join(agg, on='hadm_id')
    lm['fever_hours'] = lm.fever_hours.fillna(0)
    lm = lm[lm.tmax.notna()].copy()
    q['flow']['Valid temperature within 48 hours'] = len(lm)
    lm['fever'] = (lm.tmax >= 38.3).astype(int)
    lm['fever_380'] = (lm.tmax >= 38.0).astype(int); lm['fever_385'] = (lm.tmax >= 38.5).astype(int)
    lm['fever_24h'] = (lm.tmax_24h >= 38.3).fillna(False).astype(int)
    lm['temp_cat'] = pd.cut(lm.tmax, [0, 37.5, 38.3, 39.0, 99], right=False, labels=['<37.5', '37.5-38.2', '38.3-38.9', '>=39.0']).astype(str)
    lm['fever_burden'] = np.select([lm.fever_hours == 0, lm.fever_hours <= 2], ['0', '1-2'], '>=3')
    # Positive cultures from 24 h before to 48 h after t0 and cooling devices from t0 to 48 h.
    c.register('b2', lm[['hadm_id', 't0']])
    cult = c.execute(f"""SELECT DISTINCT b2.hadm_id FROM b2 JOIN read_parquet('{M / 'hosp/microbiologyevents.parquet'}') m ON m.hadm_id=b2.hadm_id
      WHERE m.org_name IS NOT NULL AND trim(m.org_name)<>'' AND upper(m.org_name) NOT LIKE '%CANCELLED%'
        AND coalesce(m.charttime, m.chartdate) BETWEEN b2.t0 - INTERVAL 24 HOUR AND b2.t0 + INTERVAL 48 HOUR""").df().hadm_id
    cool = c.execute(f"""SELECT DISTINCT b2.hadm_id FROM b2 JOIN read_parquet('{M / 'icu/chartevents.parquet'}') ch ON ch.hadm_id=b2.hadm_id
      WHERE ch.itemid IN ({','.join(map(str, COOL))}) AND ch.charttime BETWEEN b2.t0 AND b2.t0 + INTERVAL 48 HOUR""").df().hadm_id
    lm['pos_culture'] = lm.hadm_id.isin(set(cult)).astype(int); lm['cooling'] = lm.hadm_id.isin(set(cool)).astype(int)
    lm['log_n_temp'] = np.log(lm.n_temp)
    y = lm[lm.has_functional_outcome.astype(bool)]
    q['flow']['Primary analysis with temperature and mobility outcome available'] = len(y)
    q['crude'] = {('fever' if k else 'no_fever'): dict(n=int((y.fever == k).sum()), poor_ge2=int((y.functional_outcome[y.fever == k] >= 2).sum()),
                  death_or_hospice=int((y.functional_outcome[y.fever == k] == 4).sum())) for k in (1, 0)}
    q['outcome_distribution'] = {str(k): {str(int(a)): int(b) for a, b in v.items()} for k, v in y.groupby('fever').functional_outcome.value_counts().unstack(fill_value=0).to_dict('index').items()}
    q['by_fever'] = {('fever' if k else 'no_fever'): {v: int(lm[v][lm.fever == k].sum()) for v in ['pos_culture', 'cooling', 'mechanical_ventilation_t0_48h', 'neurosurgery_day0_1']}
                     | dict(n=int((lm.fever == k).sum()), n_temp_median=float(lm.n_temp[lm.fever == k].median())) for k in (1, 0)}
    q['missing_primary'] = {v: int(y[v].isna().sum()) for v in ['inr_first', 'platelets_first', 'creatinine_first', 'admission_glucose_mgdl', 'gcs_motor_category']}
    q['temp_cat'] = {k: int(v) for k, v in y.temp_cat.value_counts().items()}
    check('landmark_alive_after_48h', ((lm.deathtime.isna()) | (lm.deathtime > lm.t0 + pd.Timedelta(hours=48))).all())
    check('temperature_window', temp.h.between(0, 48).all())
    check('fever_consistent', ((lm.fever == 1) == (lm.tmax >= 38.3)).all())
    check('outcome_levels_0_4', set(y.functional_outcome.astype(int).unique()) <= {0, 1, 2, 3, 4})
    lm.to_parquet(P / 'cache/analysis.parquet', index=False)
    # ---------- eICU ----------
    ec = pd.read_parquet(SHARED_CACHE / 'eicu_replication_cohort.parquet')
    pt = c.execute(f"SELECT patientunitstayid, hospitaldischargeoffset, hospitaldischargestatus FROM read_parquet('{E / 'patient.parquet'}')").df()
    ec = ec.merge(pt, on='patientunitstayid', how='left', suffixes=('', '_pt'))
    q['flow']['Initial eICU cohort'] = len(ec)
    elm = ec[ec.hospitaldischargeoffset > 2880].copy()
    q['flow']['eICU 48-hour landmark (discharge more than 2,880 minutes after ICU admission)'] = len(elm)
    c.register('e', elm[['patientunitstayid']])
    vt = c.execute(f"""SELECT v.patientunitstayid,
        CASE WHEN v.temperature > 45 THEN (v.temperature-32)*5/9 ELSE v.temperature END tc
      FROM e JOIN read_parquet('{E / 'vitalperiodic.parquet'}') v USING(patientunitstayid)
      WHERE v.observationoffset BETWEEN 0 AND 2880 AND v.temperature IS NOT NULL""").df()
    nc = c.execute(f"""SELECT n.patientunitstayid,
        CASE WHEN try_cast(n.nursingchartvalue AS DOUBLE) > 45 THEN (try_cast(n.nursingchartvalue AS DOUBLE)-32)*5/9
        ELSE try_cast(n.nursingchartvalue AS DOUBLE) END tc
      FROM e JOIN read_parquet('{E / 'nursecharting.parquet'}') n USING(patientunitstayid)
      WHERE n.nursingchartoffset BETWEEN 0 AND 2880 AND n.nursingchartcelltypevalname IN ('Temperature (C)', 'Temperature (F)')""").df()
    et = pd.concat([vt, nc]); et = et[(et.tc >= 32) & (et.tc <= 43)]
    ea = et.groupby('patientunitstayid').agg(tmax=('tc', 'max'), n_temp=('tc', 'size'))
    elm = elm.join(ea, on='patientunitstayid'); elm = elm[elm.tmax.notna()].copy()
    elm['fever'] = (elm.tmax >= 38.3).astype(int); elm['log_n_temp'] = np.log(elm.n_temp)
    q['flow']['eICU admissions with a valid temperature within 48 hours'] = len(elm)
    q['eicu_crude'] = {('fever' if k else 'no_fever'): dict(n=int((elm.fever == k).sum()), deaths=int(elm.in_hospital_mortality[elm.fever == k].sum()),
                       home=int(elm.discharge_home[elm.fever == k].fillna(0).sum()), hospitals=int(elm.hospitalid[elm.fever == k].nunique())) for k in (1, 0)}
    check('eicu_unique', elm.patientunitstayid.is_unique)
    elm.to_parquet(P / 'cache/eicu_analysis.parquet', index=False)
    q['assertion_summary'] = {'passed': sum(a['passed'] for a in q['assertions']), 'failed': sum(not a['passed'] for a in q['assertions'])}
    (P / 'results/01_build_qc.json').write_text(json.dumps(q, ensure_ascii=False, indent=1, default=float) + '\n', encoding='utf-8')
    print(json.dumps(q, ensure_ascii=False, indent=1, default=float))
    if q['assertion_summary']['failed']: raise RuntimeError('Cohort construction failed one or more checks')


if __name__ == '__main__':
    main()
