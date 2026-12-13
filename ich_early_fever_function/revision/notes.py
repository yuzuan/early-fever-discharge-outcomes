from common import *
import re
c=db();a,d=get_main()
c.register('b',a[['hadm_id','subject_id']])
# Retain structured categories only. Never write clinical note text.
n=c.sql(f"""select hadm_id,regexp_replace(coalesce(text,''),'\s+',' ','g') as txt from read_csv_auto('{NOTE}/discharge.csv.gz',max_line_size=5000000) join b using(subject_id,hadm_id) order by hadm_id,charttime,note_seq,note_id""").df()
labels=['Ambulatory - Independent','Ambulatory - requires assistance','Out of Bed with assistance','Bedbound']
reg=[re.compile('Activity Status: *'+l,re.I) for l in labels]
pre=re.compile(r'(?:at baseline|prior to (?:admission|injury|the fall)|before (?:admission|injury)|premorbid|baseline (?:function|mobility))[^.!?;:]{0,70}?(?:walks?|ambulat(?:ion|es?|ing|ory))[^.!?;]{0,30}?(?:independen|without (?:help|assistance|a device))|(?:walks?|ambulat(?:ion|es?|ing|ory)) (?:independently|without assistance) at baseline',re.I)
rows=[]
for k,g in n.groupby('hadm_id'):
 t=' '.join(g.txt)
 grades=[i for i,p in enumerate(reg) if p.search(t)]
 last=[i for i,p in enumerate(reg) if p.search(g.txt.iloc[-1])]
 rows.append(dict(hadm_id=k,notes=len(g),has_field=int('activity status:' in t.lower()),old=min(grades,default=np.nan),last=min(last,default=np.nan),conflict=int(len(grades)>1),pre_screener=int(bool(pre.search(t)))))
z=a.merge(pd.DataFrame(rows),on='hadm_id',how='left')
assert (z.notes.fillna(0)==z.note_count).all() and (z.activity_grade.fillna(-1)==z.old.fillna(-1)).all()
z['new']=z['last'].mask(z.functional_outcome.eq(4),4)
z['delta']=z.new.fillna(-1).ne(z.functional_outcome.fillna(-1))
z[['hadm_id','has_field','last','conflict','pre_screener','new','delta']].to_parquet(C/'notes.parquet',index=False)
r=z.assign(included=z.functional_outcome.notna(),missing_note=z.notes.isna(),field_missing=z.notes.notna() & z.has_field.eq(0),unmatched=z.has_field.eq(1)&z.old.isna(),multi=z.notes.gt(1)).groupby(['included','fever']).agg(n=('hadm_id','size'),no_note=('missing_note','sum'),no_field=('field_missing','sum'),unmatched=('unmatched','sum'),multi=('multi','sum'),conflict=('conflict','sum'),reclassified_or_lost=('delta','sum'),pre_screen=('pre_screener','sum')).reset_index()
print(r.to_string(index=False));save(r,'notes')
