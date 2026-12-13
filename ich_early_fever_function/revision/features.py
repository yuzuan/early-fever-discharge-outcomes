from common import *
m=load('02_models.py')
a,d=get_main()
base=pd.read_parquet(SHARED_CACHE/'analysis.parquet')
e=pd.read_parquet(P/'cache/eicu_analysis.parquet')
eb=pd.read_parquet(SHARED_CACHE/'eicu_replication_cohort.parquet')
c=db()
ep=c.execute(f"select patientunitstayid,hospitaldischargeoffset from '{E}/patient.parquet'").df()
eb=eb.merge(ep,on='patientunitstayid',validate='1:1')
def cache(n):return pd.read_parquet(C/(n+'.parquet'))
def hrs(t):return t.dt.total_seconds()/3600
def med(x):
 v=x.dropna().astype(float)
 if v.empty:return ''
 return '%.2f [%.2f, %.2f]'%tuple(v.quantile([.5,.25,.75]))
def cnt(x):return int(x.fillna(False).sum())
def report_group(t,db):
 L=[]
 for g,q in t.groupby('group'):
  L.append(dict(db=db,group=g,n=len(q),age=med(q.age if db=='M' else q.age_numeric),trauma_incl_both=cnt(q.traumatic),intubated=cnt(q.gcs_intubated if db=='M' else q.intubated),death=cnt(q.in_hospital_mortality),motor_1_3=cnt(q.gcs_motor_category.eq('1-3') if db=='M' else q.motor.isin([1,2,3]))))
 return L
base['group']=np.select([hrs(base.deathtime-base.t0).le(48),hrs(base.dischtime-base.t0).le(48)&base.hospital_expire_flag.eq(1),hrs(base.dischtime-base.t0).le(48),~base.hadm_id.isin(a.hadm_id),~base.hadm_id.isin(d.hadm_id)],['early_death','early_expired_no_early_timestamp','early_live','no_temp','no_composite'],'included')
eb['group']=np.select([eb.hospitaldischargeoffset.isna(),eb.hospitaldischargeoffset.le(2880)&eb.in_hospital_mortality.eq(1),eb.hospitaldischargeoffset.le(2880)&eb.in_hospital_mortality.eq(0),eb.hospitaldischargeoffset.le(2880),~eb.patientunitstayid.isin(e.patientunitstayid)],['unknown_time','early_death','early_live','early_unknown','no_temp'],'included')
save(report_group(base,'M')+report_group(eb,'E'),'flow')
z=d.set_index('hadm_id',drop=False).copy()
z['icu_h']=hrs(z.intime-z.t0)
z['gcs_h']=hrs(z.gcs_charttime-z.t0);z['ct_h']=hrs(z.first_ct_time-z.t0)
z['end_h']=pd.concat([hrs(z.dischtime-z.t0),hrs(z.deathtime-z.t0)],axis=1).min(axis=1)
ch=cache('char')
t=ch[ch.itemid.isin([223761,223762])].copy()
t['tc']=np.where(t.itemid.eq(223761),(t.valuenum-32)*5/9,t.valuenum)
t=t[t.tc.between(32,43)]
w=t[t.h.le(48)].copy()
assert (w.groupby('hadm_id').size().reindex(a.hadm_id).values==a.n_temp).all()
assert np.allclose(w.groupby('hadm_id').tc.max().reindex(a.hadm_id),a.tmax)
w=w[w.hadm_id.isin(z.index)]
z['first_f']=w[w.tc.ge(38.3)].groupby('hadm_id').h.min()
z['first_temp']=w.groupby('hadm_id').h.min()
assert z.first_f.notna().eq(z.fever).all()
z['f375']=z.tmax.gt(37.5)
z['at375']=z.tmax.eq(37.5)
z['f24']=z.tmax_24h.ge(38.3)
z['avail24']=z.tmax_24h.notna()
z['late12']=~z.first_f.le(12)&z.index.isin(w[w.h.gt(12)].hadm_id)&z.index.isin(w[w.h.le(12)].hadm_id)
z['poslate']=z.first_f.gt(12)
z['ctavail']=z.first_ct_note_id.notna()
z['conflict']=cache('notes').set_index('hadm_id').conflict.reindex(z.index).eq(1)
z['hospice']=z.discharge_location.eq('HOSPICE')&z.hospital_expire_flag.eq(0)
z['death']=z.hospital_expire_flag.eq(1)
assert z.functional_outcome.eq(4).eq(z.hospice|z.death).all()
z['both']=z.disease_type.eq('both')
z['trauma']=z.disease_type.eq('traumatic');z['ich']=z.disease_type.eq('spontaneous')
z['period2']=z.year_group.eq('2017 - 2019')
z['motor']=z.gcs_motor_category.astype(str)
z['n48']=z.n_temp
z['tmax_w']=z.tmax.clip(*z.tmax.quantile([.01,.99]))
site=ch[ch.itemid.eq(224642)][['hadm_id','h','v']]
def summarize_temp(reads,sites,pt,db):
 keys=['hadm_id','h']
 s=sites.copy();s['v']=s.v.str.strip().str.lower()
 s['site']=np.select([s.v.isin(['rectal','esophogeal','esophageal','blood','core','bladder','pulmonary artery','esophagus']),s.v.isin(['oral','axillary','temporal','tympanic','skin','ear','axilla','temporal artery'])],['core','peripheral'],'unknown')
 ss=s.groupby(keys).site.agg(['nunique','first'])
 ss.loc[ss['nunique']!=1,'first']='unknown'
 x=reads.join(ss['first'].rename('site'),on=keys);x['site']=x.site.fillna('unknown')
 y=x.assign(rounded=x.tc.round(1)).groupby(keys).agg(tc=('tc','median'),nd=('rounded','nunique'),nr=('tc','size'),site=('site','first')).reset_index()
 y['gap']=y.groupby('hadm_id').h.diff()
 y['slot']=(y.h//6).clip(upper=7)
 y['dst']=(y.h-(6*y.slot+3)).abs()
 sel=y.sort_values(['dst','h']).drop_duplicates(['hadm_id','slot'])
 out=pt.copy()
 out['uniq']=y.groupby('hadm_id').size()
 out['gap']=y.groupby('hadm_id').gap.max()
 out['hfirst']=y.groupby('hadm_id').h.min();out['hlast']=y.groupby('hadm_id').h.max()
 out['blocks']=sel.groupby('hadm_id').size()
 out['adequate']=(sel[sel.slot<4].groupby('hadm_id').size().reindex(pt.index).ge(3) & sel[sel.slot>=4].groupby('hadm_id').size().reindex(pt.index).ge(3))
 out['sampled']=sel.groupby('hadm_id').tc.max().ge(38.3)
 out['dedup']=y.groupby('hadm_id').tc.max().ge(38.3)
 co=y[y.site=='core']
 out['ncore']=co.groupby('hadm_id').size().reindex(pt.index,fill_value=0)
 out['fcore']=co.groupby('hadm_id').tc.max().reindex(pt.index).ge(38.3)
 out['coreboth']=out.index.isin(co[co.h<24].hadm_id)&out.index.isin(co[co.h>=24].hadm_id)
 R=[]
 for f,g in out.groupby('fever'):
  b=y[y.hadm_id.isin(g.index)];v=x[x.hadm_id.isin(g.index)]
  R.append(dict(db=db,fever=f,n=len(g),readings=len(v),unique_times=len(b),dup_times=cnt(b.nr.gt(1)),discord_times=cnt(b.nd.gt(1)),core=cnt(v.site.eq('core')),peripheral=cnt(v.site.eq('peripheral')),unknown=cnt(v.site.eq('unknown')),anycore=cnt(g.ncore.gt(0)),bothcore=cnt(g.coreboth),times=med(g.uniq),first=med(g.hfirst),last=med(g.hlast),span=med(g.hlast-g.hfirst),max_gap=med(g.gap),adequate=cnt(g.adequate),sampled_pos=cnt(g.adequate&g.sampled)))
 return out,R
z,records=summarize_temp(w,site,z,'M')
enc=cache('enc').rename(columns={'patientunitstayid':'hadm_id','tm':'h'})
ept=cache('ept').rename(columns={'patientunitstayid':'hadm_id','tm':'h'})
eloc=enc[enc.label.eq('Temperature Location')].copy();eloc['h']/=60
en=enc[enc.label.isin(['Temperature (C)','Temperature (F)'])].copy();en['val']=pd.to_numeric(en.v,errors='coerce')
for f in [en,ept]:
 f['h']/=60
 f['tc']=np.where(f.val>45,(f.val-32)*5/9,f.val)
en=en[en.tc.between(32,43)]
et=pd.concat([en,ept[ept.tc.between(32,43)]])
assert (et.groupby('hadm_id').size().reindex(e.patientunitstayid).values==e.n_temp).all()
assert np.allclose(et.groupby('hadm_id').tc.max().reindex(e.patientunitstayid),e.tmax)
ez,recs=summarize_temp(et,eloc,e.set_index('patientunitstayid'), 'E')
save(records+recs,'monitor')
nurse=en.groupby('hadm_id').agg(tmax=('tc','max'),n_temp=('tc','size'))
etab=e.set_index('patientunitstayid').drop(columns=['tmax','n_temp']).join(nurse).dropna(subset=['tmax']).reset_index()
etab['fever']=etab.tmax.ge(38.3).astype(int);etab['log_n_temp']=np.log(etab.n_temp)
etab.to_parquet(C/'nurse.parquet',index=False)
ez[ez.adequate].reset_index().to_parquet(C/'eadequate.parquet',index=False)
L=[]
for end in [72,168]:
 valid=t[t.h.le(end)&t.hadm_id.isin(z.index)]
 ok=z.end_h.gt(end)
 for st in range(48,end,24):
  ok=ok&z.index.isin(valid[valid.h.gt(st)&valid.h.le(st+24)].hadm_id)
 z[f'elig{end}']=ok
 z[f'n{end}']=valid.groupby('hadm_id').size()
 z[f'f{end}']=valid.groupby('hadm_id').tc.max().ge(38.3)
 L.append(dict(end=end,base=len(z),early_death=cnt(z.death&z.end_h.le(end)),early_live=cnt(~z.death&z.end_h.le(end)),at_risk=cnt(z.end_h.gt(end)),covered=cnt(ok),early_fever=cnt(ok&z.fever.eq(1)),any_fever=cnt(ok&z[f'f{end}']),new_fever=cnt(ok&z[f'f{end}']&z.fever.eq(0))))
save(L,'long_windows')
icu=t.join(z.icu_h,on='hadm_id')
icu=icu[(icu.h-icu.icu_h).between(0,48)]
z['nicu']=icu.groupby('hadm_id').size()
z['ficu']=icu.groupby('hadm_id').tc.max().reindex(z.index).ge(38.3)
z['eligicu']=(z.end_h-z.icu_h).gt(48)&z.nicu.gt(0)
# Shared injury severity variables. Leave values missing when no usable record exists.
early=ch[ch.h.le(12)].sort_values('h')
pup=early[early.itemid.isin([227121,227288])].copy()
pup['v']=pup.v.str.strip().map({'Brisk':0,'Sluggish':1,'Non-reactive':2})
pair=pup.pivot_table(index=['hadm_id','h'],columns='itemid',values='v',aggfunc='max').dropna().reset_index().drop_duplicates('hadm_id').set_index('hadm_id')
z['pupil']=pair[[227121,227288]].max(axis=1)
z['pup_h']=pair.h
for f,ids,lo,hi in [('bp',[220050,220179],30,300),('o2',[220277],30,100)]:
 v=early[early.itemid.isin(ids)&early.valuenum.between(lo,hi)].sort_values(['h','itemid'])
 z[f]=v.groupby('hadm_id').valuenum.first()
 z[f+'min']=v.groupby('hadm_id').valuenum.min()
 z[f+'h']=v.groupby('hadm_id').h.first()
z['sev']=z[['bp','o2','pupil']].notna().all(axis=1)
z['sevbefore']=z.sev&(z.first_f.isna()|z[['bph','o2h','pup_h']].max(axis=1).lt(z.first_f))
z['sev12']=z.sev&z.late12&z.gcs_h.le(12)&(z.ct_h.le(12)|z.ct_h.isna())
z['gcs_after']=z.gcs_h.gt(z.first_f);z['ct_after']=z.ct_h.gt(z.first_f)
z['limited']=z.index.isin(ch[ch.itemid.isin([223758,228687,229784])&ch.v.str.contains('DNR|DNAR|DNI|Comfort',na=False)].hadm_id)
z['cmo']=z.index.isin(ch[ch.v.eq('Comfort measures only')].hadm_id)
icp=ch[ch.h.le(48)&ch.itemid.isin([220765,227989,229518])&ch.valuenum.between(-5,100)]
z['icp_any']=z.index.isin(icp.hadm_id);z['icp22']=z.index.isin(icp[icp.valuenum.gt(22)].hadm_id)
dx=cache('dx')
def codes(nine,ten):
 ix=(dx.ver.eq(9)&dx.dx.str.match(nine))|(dx.ver.eq(10)&dx.dx.str.match(ten))
 return z.index.isin(dx[ix].hadm_id)
z['epidural']=codes('852[45]','S064')
z['subdural']=codes('852[23]','S065')
z['tsah']=codes('852[01]','S066')
z['traumatic_bleed']=codes('85[23]','S06[456]|S063[45678]')
z['contusion_or_focal']=codes('851','S063')
z['unspecified']=codes('854','S069')
z['spine']=codes('80[56]|952','S12|S14[01]|S22[01]|S24[01]|S32[0-2]|S34[01]')
z['pelvis']=codes('808','S32[3-689]')
z['leg']=codes('8(2[0-9])|89[678]','S72|S82|S92|S78|S88|S98')
z['extra']=z.spine|z.pelvis|z.leg
z['infra']=codes('(?!)','I61[34]')
z['supra']=codes('(?!)','I61[012]')
z['loc_known']=z.infra|z.supra
z['sahcode']=codes('430','I60')
# Diagnosis fields and timing of the first culture and interventions.
cu=cache('cult')
assert (z.index.isin(cu[cu.pos].hadm_id)==z.pos_culture.astype(bool)).all()
z['cultgroup']=np.select([z.pos_culture.eq(1),z.index.isin(cu[cu.cancelled].hadm_id),z.index.isin(cu.hadm_id)],['organism','cancel_flag','no_organism'],'no_sample')
rx=cache('emar')
rx=rx[rx.event_txt.isin(['Administered','Started','Administered Bolus from IV Drip','Administered in Other Location'])&rx.h.ge(0)]
rx=rx[~rx.med.str.contains('cream|ointment|ophth|otic |topical|lock |drops|gel |nebul',na=False)]
rxs={'acetaminophen':'acetaminophen|tylenol|paracetamol','sedative':'midazolam|dexmedetomidine|propofol|lorazepam','blocker':'rocuronium|cisatracurium|vecuronium|succinylcholine','antibiotic':'cefazolin|ceftriaxone|ceftazidime|cefepime|vancomycin|meropenem|imipenem|ertapenem|ampicillin|amoxicillin|piperacillin|azithromycin|levofloxacin|ciprofloxacin|clindamycin|metronidazole|linezolid|daptomycin|gentamicin|doxycycline|unasyn|zosyn|nafcillin|oxacillin'}
iv=ch[ch.h.le(48)]
events={'culture_timed':cu[~cu.dateonly],'device_on':iv[iv.itemid.eq(225052)&iv.v.eq('On')],'target_temp':iv[iv.itemid.eq(227627)&iv.valuenum.between(30,41)],'shiver_assessed':iv[iv.itemid.eq(228318)],'shiver_present':iv[iv.itemid.eq(228318)&iv.v.str.match('Mild|Moderate|Severe',na=False)]}
for name,pat in rxs.items(): events[name]=rx[rx.med.str.contains(pat,na=False)]
events['antibiotic_no_cefazolin']=events['antibiotic'][~events['antibiotic'].med.str.contains('cefazolin')]
records=[]
for name,v in events.items():
 h=v.groupby('hadm_id').h.min().reindex(z.index)
 z[name]=h.notna()
 records.append(dict(variable=name,below=cnt(h.notna()&z.fever.eq(0)),fever=cnt(h.notna()&z.fever.eq(1)),before=cnt(h.lt(z.first_f)),same=cnt(h.eq(z.first_f)),after=cnt(h.gt(z.first_f))))
save(records,'interventions')
z['dateonly']=z.index.isin(cu[cu.dateonly].hadm_id)
z['emar_any']=z.index.isin(rx.hadm_id)
z['culture_abx']=z.antibiotic&z.cultgroup.ne('no_sample')
save(cu[cu.hadm_id.isin(z.index)].join(z.fever,on='hadm_id').groupby(['spec','fever']).hadm_id.nunique().reset_index(name='patients'),'specimens')
save(z.groupby(['fever','cultgroup']).size().reset_index(name='n'),'culture')
for name in ['trauma','ich','both']:
 z[name]=z[name].astype(bool)
R=[]
for name,yy in [('M',z),('E',e.rename(columns={'disease_type_cat':'disease_type'}))]:
 for dxg,g in yy.groupby('disease_type'):
  R.append(dict(db=name,dx=dxg,n=len(g),fever=cnt(g.fever),maxT=med(g.tmax),below375=cnt(g.tmax<37.5),eq375=cnt(g.tmax==37.5),gt375=cnt(g.tmax>37.5),from375=cnt(g.tmax.between(37.5,38.3,inclusive='left')),from383=cnt(g.tmax.between(38.3,39,inclusive='left')),from390=cnt(g.tmax.ge(39))))
save(R,'temperature_dx')
save(z.groupby(['disease_type','year_group']).fever.agg(['size','sum']).reset_index(),'years')
save(z.groupby('disease_type')[['subdural','epidural','tsah','traumatic_bleed','contusion_or_focal','unspecified','spine','pelvis','leg','extra','infra','supra','loc_known','sahcode']].sum().reset_index(),'lesions')
save(z.groupby('fever')[['death','hospice','conflict','ctavail','sev','sevbefore','sev12','ct_after','gcs_after','icp_any','icp22','limited','cmo','dateonly','emar_any','cooling','at375','f375','f24','avail24','extra','eligicu']].sum().reset_index(),'counts')
save(z.groupby('fever')[['icu_h','first_temp','gcs_h','ct_h','first_f','pup_h','bph','o2h']].agg(med).reset_index(),'timing')
save(z.groupby('adequate').agg(n=('fever','size'),intub=('gcs_intubated','sum'),fever=('fever','sum'),motor6=('motor',lambda t:cnt(t.eq('6'))),age=('age',med)).reset_index(),'coverage')
cols='tmax tmax_w f375 f24 avail24 late12 poslate ctavail conflict hospice death both trauma ich period2 motor n48 first_f blocks adequate sampled dedup ncore fcore coreboth elig72 elig168 f72 f168 n72 n168 eligicu ficu nicu pupil bp o2 bpmin o2min sev sevbefore sev12 gcs_h ct_h gcs_after ct_after limited cmo extra traumatic_bleed subdural epidural tsah contusion_or_focal infra supra cultgroup antibiotic antibiotic_no_cefazolin culture_abx device_on acetaminophen cooling'.split()
assert np.array_equal(z.index,d.hadm_id)
z[cols].to_csv(C/'extra.csv',index=False)
# Table 1. Compute absolute standardized differences by level using pooled within-group SDs for continuous variables.
prep=m.prep(d)
rows=[]
def smd(n,s,bin=False):
 x=s[prep.fever==0].dropna().astype(float);y=s[prep.fever==1].dropna().astype(float)
 den=np.sqrt((x.mean()*(1-x.mean())+y.mean()*(1-y.mean()))/2) if bin else np.sqrt((x.var()+y.var())/2)
 if den>0:rows.append(dict(variable=n,below=cnt(x) if bin else med(x),fever=cnt(y) if bin else med(y),n0=len(x),n1=len(y),abs_SMD=abs(x.mean()-y.mean())/den))
for name in m.U.CATEGORY_LEVELS:
 for lv in prep[name].unique():smd(name+'/'+str(lv),prep[name].eq(lv),True)
for name in ['age','inr_first','platelets_first','creatinine_first','admission_glucose_mgdl','n_temp','tmax']:
 smd(name,prep[name])
 if prep[name].isna().any():smd(name+'_missing',prep[name].isna(),True)
for name in ['mechanical_ventilation_t0_48h','neurosurgery_day0_1','pos_culture','cooling']:smd(name,prep[name],True)
smd('los_days',hrs(prep.dischtime-prep.admittime)/24)
save(rows,'smd')
