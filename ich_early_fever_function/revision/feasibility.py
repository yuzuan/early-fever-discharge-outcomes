from common import *
c=db();a,d=get_main()
c.register('p',d[['hadm_id','t0','first_ct_note_id','disease_type','fever']])
# Count possible hematoma volume descriptions without saving report text. Ignore dimensions and contrast volumes.
x=c.sql(fr"""with t as (
select p.disease_type, regexp_replace(lower(r.text),'\s+',' ','g') as txt
from read_csv_auto('{NOTE}/radiology.csv.gz',max_line_size=4000000) r join p on r.note_id=p.first_ct_note_id)
select disease_type,count(*) as ct_count,
sum(regexp_matches(txt,'(hematoma|hemorrhage|haemorrhage|blood|bleed)[^.;]{{0,100}}[0-9]+(\.[0-9]+)? *(ml|cc|cm3)\b')) as volume_candidates,
sum(regexp_matches(txt,'[0-9]+(\.[0-9]+)? *(ml|cc|cm3)\b[^.;]{{0,80}}(hematoma|hemorrhage|haemorrhage|blood|bleed)')) as reverse_candidates
from t group by disease_type""").df()
save(x,'ct_screen')
# Check whether structured fields distinguish the codes of interest and report aggregate counts.
q=c.sql(f"""select itemid,label from '{M}/icu/d_items.parquet' where regexp_matches(label,'WFNS|hunt.*hess|hematoma|ambulatory aid|prior.*(function|mobility)|premorbid|withdraw.*(care|life)|life.support|functional status|mobility status','i')""").df()
save(q,'field_screen')
r=c.sql(f"""select icd_version,icd_code,long_title from '{M}/hosp/d_icd_diagnoses.parquet' where (icd_version=10 and icd_code like 'I60%') or (icd_version=9 and icd_code='430')""").df()
save(r,'sah_codes')
print(x.to_string(index=False),len(r))
