from common import *
c=db();a,d=get_main()
c.register('b',a[['hadm_id','t0','intime','dischtime']])
e=pd.read_parquet(P/'cache/eicu_analysis.parquet')
c.register('ee',e[['patientunitstayid']])
def get(n,s):
 t=c.execute(s).df();t.to_parquet(C/(n+'.parquet'),index=False);print(n,len(t),flush=True)
get('char',f"""select hadm_id, itemid, epoch(charttime-t0)/3600 as h, valuenum, case when itemid in (224642,227121,227288,223758,228687,229784,225052,224106,227629,228318) then value end as v
from read_parquet('{M}/icu/chartevents.parquet') join b using(hadm_id)
where itemid in (223761,223762,224642,227121,227288,220050,220179,220277,220765,227989,229518,223758,228687,229784,224106,225052,227627,227629,228318) and charttime between t0 and dischtime and (charttime<=greatest(t0+interval 7 day,intime+interval 48 hour) or itemid in (223758,228687,229784))""")
get('dx',f"""select hadm_id,icd_version ver,replace(upper(trim(icd_code)),'.','') as dx,seq_num from '{M}/hosp/diagnoses_icd.parquet' join b using(hadm_id)""")
get('cult',f"""select hadm_id,epoch(coalesce(charttime,chartdate)-t0)/3600 as h,charttime is null as dateonly, (org_name is not null and trim(org_name)<>'' and upper(org_name) not like '%CANCELLED%') as pos,upper(coalesce(org_name,'')) like '%CANCELLED%' as cancelled, spec_type_desc spec from '{M}/hosp/microbiologyevents.parquet' join b using(hadm_id) where coalesce(charttime,chartdate) between t0-interval 24 hour and t0+interval 48 hour""")
get('emar',f"""select hadm_id,epoch(charttime-t0)/3600 as h,lower(medication) med,event_txt from '{M}/hosp/emar.parquet' join b using(hadm_id) where charttime between t0-interval 24 hour and t0+interval 48 hour""")
get('ept',f"""select patientunitstayid, observationoffset as tm, temperature as val from '{E}/vitalperiodic.parquet' join ee using(patientunitstayid) where observationoffset between 0 and 2880 and temperature is not null""")
get('enc',f"""select patientunitstayid,nursingchartoffset as tm,nursingchartcelltypevalname as label,nursingchartvalue as v from '{E}/nursecharting.parquet' join ee using(patientunitstayid) where nursingchartoffset between 0 and 2880 and (lower(nursingchartcelltypevalname) like '%temp%' or lower(nursingchartcelltypevallabel) like '%temperature%')""")
