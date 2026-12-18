"""Deterministic, anonymous UC summaries (client specification, December 2026)."""
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'internal_docs/UC_20260501(follow_up_20260211)_long.xlsx'
HEADERS = {'UC_baseline': 1, 'UC_cpy': 0, 'UC_histo': 0, 'UC_lab': 0, 'UC_med': 1, 'UC_event': 1}
SEGMENTS = dict(a='ascending colon', t='transverse colon', d='descending colon', s='sigmoid colon', r='rectum')
LABELS = {
 'sex': {0: 'female', 1: 'male'}, 'extent': {1: 'proctitis', 2: 'left-sided colitis', 3: 'pancolitis'},
 'smoking': {0: 'never smoker', 1: 'former smoker', 2: 'current smoker'},
 'route': {0: 'oral', 1: 'rectal', 2: 'enema', 3: 'intravenous', 4: 'subcutaneous'},
 'med_class': {0: '5-ASA', 1: 'immunomodulator', 2: 'steroid', 3: 'biologic', 4: 'small molecule'},
 'event': {0: 'ED visit', 1: 'hospitalization', 2: 'early outpatient visit', 3: 'operation', 4: 'colorectal cancer', 5: 'clinical trial', 6: 'IBD-related death', 7: 'other death'},
}
FREQUENCY = dict(QD='once daily', BID='twice daily', TID='three times daily', QOD='every other day', TIW='three times a week', BIW='twice a week', **{f'Q{n}W': f'every {n} weeks' for n in [2,4,8,12]})
WINDOWS = {
 'mezavant xl': ((4,8),(5.5,10)), 'asacol': ((4,8),(5.5,10)), 'pentasa pr': ((4,8),(5.5,10)), 'pentasa pr granule': ((4,8),(5.5,10)),
 'predonine': ((3,8),(4,8)), 'imuran': ((12,18),(12,18)),
 **{n: ((4,12),(6,12)) for n in ['infliximab','adalimumab','golimumab']},
 'vedolizumab': ((9,17.5),(10,17.5)),
 **{n: ((6,16),(8,16)) for n in ['ustekinumab','risankizumab','guselkumab','mirikizumab']},
 **{n: ((3,8),(4,10)) for n in ['tofacitinib','upadacitinib','filgotinib']},
 **{n: ((5.5,12),(6.8,12)) for n in ['ozanimod','etrasimod']},
}

def number(v):
    return None if pd.isna(v) else float(v)

def code(v):
    return None if pd.isna(v) else int(float(v))

def label(kind, v):
    return LABELS[kind].get(code(v), 'Not recorded')

def date(v):
    return None if pd.isna(v) else pd.Timestamp(v).strftime('%Y/%m/%d')

def age(birth, at):
    if pd.isna(birth) or pd.isna(at): return None
    return at.year-birth.year-((at.month,at.day)<(birth.month,birth.day))

class ClinicalDataError(ValueError):
    """Messages contain anonymous row locators only."""

class ClinicalDataset:
    def __init__(self, path=DATASET):
        self.path = Path(path)
        self.tables = {}
        for sheet, header in HEADERS.items():
            df = pd.read_excel(path, sheet_name=sheet, header=header)
            df = df.loc[:, [c for c in df if c != 'name' and not str(c).startswith('Unnamed:')]]
            # Exclude all annotation columns, not merely those named Unnamed.
            allowed = {
                'UC_baseline': ['id','date_cpy','birthday','sex','date_onset','extent','bl_mayo_s','bl_mayo_b','bl_mayo_p','smoking','family_hx_crc','psc'],
                'UC_cpy': ['id','date_cpy']+[f'mes_{s}' for s in SEGMENTS],
                'UC_histo': ['id','date_cpy']+[f'nancy_{s}' for s in SEGMENTS],
                'UC_lab': ['id','lab_date','lab_item','lab_value','lab_unit'],
                'UC_med': ['id','start_date','end_date','med_class','med_name','route','dose','interval','cause_end'],
                'UC_event': ['id','event','event_date','event_type_1','event_type_2'],
            }[sheet]
            df = df[allowed].copy()
            for col in df:
                if col in ['birthday','date_onset'] or 'date' in col:
                    raw = df[col]
                    parsed = pd.to_datetime(raw, errors='coerce')
                    if (raw.notna() & parsed.isna()).any():
                        raise ClinicalDataError(f'{sheet}: invalid date in column {col}')
                    df[col] = parsed
            self.tables[sheet] = df
        mapping = {v: i+1 for i,v in enumerate(self.tables['UC_baseline']['id'].drop_duplicates())}
        for sheet, df in self.tables.items():
            df['id'] = df['id'].map(mapping)
            if df['id'].isna().any(): raise ClinicalDataError(f'{sheet}: patient missing from baseline')
            df['id'] = df['id'].astype(int)
        self.patient_count = len(mapping)

    def anonymous_tables(self):
        return {s: d.copy() for s,d in self.tables.items()}

    def _validate(self, t):
        def fail(sheet, row, message):
            raise ClinicalDataError(f'{sheet}, Excel row {int(row)+HEADERS[sheet]+2}: {message}')
        b = t['UC_baseline']
        for col in ['birthday','sex','date_onset','extent','smoking','family_hx_crc','psc']:
            if b[col].nunique(dropna=False)>1: fail('UC_baseline', b.index[0], f'inconsistent {col}')
        for sheet,prefix,maximum in [('UC_baseline','bl_mayo_',3),('UC_cpy','mes_',3),('UC_histo','nancy_',4)]:
            cols = ['bl_mayo_s','bl_mayo_b','bl_mayo_p'] if sheet=='UC_baseline' else [prefix+s for s in SEGMENTS]
            for idx,row in t[sheet].iterrows():
                for col in cols:
                    v = number(row[col])
                    if v is not None and (v<0 or v>maximum or not v.is_integer()): fail(sheet,idx,f'invalid {col}')
        duplicates = t['UC_cpy'].duplicated(['id', 'date_cpy'], keep=False)
        if duplicates.any():
            fail('UC_cpy', t['UC_cpy'].index[duplicates][0], 'duplicate colonoscopy date')
        for idx,row in t['UC_cpy'].iterrows():
            if len(t['UC_histo'][t['UC_histo'].date_cpy==row.date_cpy])!=1: fail('UC_cpy',idx,'expected exactly one matching histology row')
        first=b.iloc[0]
        if pd.notna(first.birthday) and pd.notna(first.date_onset) and first.birthday>=first.date_onset: fail('UC_baseline',b.index[0],'birthday must precede onset')
        if pd.notna(first.date_onset) and first.date_onset>t['UC_cpy'].date_cpy.min(): fail('UC_baseline',b.index[0],'onset after first colonoscopy')
        for idx,row in t['UC_med'].iterrows():
            if pd.notna(row.med_name) and (pd.isna(row.start_date) or (pd.notna(row.end_date) and row.start_date>row.end_date)): fail('UC_med',idx,'invalid medication dates')
        for item,rows in t['UC_lab'].groupby('lab_item'):
            if rows.lab_unit.nunique()!=1 or pd.to_numeric(rows.lab_value,errors='coerce').isna().any(): fail('UC_lab',rows.index[0],'invalid lab value or inconsistent unit')
        for _,rows in self.tables['UC_med'].dropna(subset=['med_name']).groupby('med_name'):
            if rows.med_class.nunique()!=1: raise ClinicalDataError('UC_med: inconsistent medication class')

    def summary(self, patient_id, entered_date):
        try:
            value = float(patient_id)
            if isinstance(patient_id, bool) or not math.isfinite(value) or not value.is_integer() or value < 1:
                raise ValueError
            pid = int(value)
        except (TypeError, ValueError, OverflowError):
            raise ClinicalDataError('Patient number must be a positive integer') from None
        t={s:d[d.id==pid].copy() for s,d in self.tables.items()}
        if t['UC_baseline'].empty: raise ClinicalDataError('Unknown anonymous patient number')
        self._validate(t)
        entered=pd.Timestamp(entered_date).normalize()
        if pd.isna(entered): raise ClinicalDataError('An entered date is required')
        cp=t['UC_cpy'].loc[lambda d:d.date_cpy<=entered].sort_values('date_cpy')
        if cp.empty: raise ClinicalDataError('No colonoscopy on or before the entered date')
        index=cp.iloc[-1].date_cpy
        b=t['UC_baseline'].iloc[0]
        flags=[]
        def nearest(df,col):
            return df.assign(_gap=(df[col]-index).dt.days).dropna(subset=[col]).assign(_abs=lambda d:d._gap.abs()).sort_values(['_abs',col]).head(1)
        def measurement(name,df,col,value):
            rows=nearest(df,col)
            if rows.empty:
                flags.append(f'{name} is not recorded.')
                return dict(value=None,date=None,gap_days=None,usable=False)
            r=rows.iloc[0]; gap=int(r._gap); usable=abs(gap)<=90
            if not usable: flags.append(f'{name} was measured {abs(gap)} days {"before" if gap<0 else "after"} the index date and is not used.')
            measured = value(r)
            if measured is None:
                flags.append(f'{name} is not recorded.')
            return dict(value=measured,date=date(r[col]),gap_days=gap,usable=usable and measured is not None)
        partial=measurement('Partial Mayo',t['UC_baseline'],'date_cpy',lambda r: sum(float(r[c]) for c in ['bl_mayo_s','bl_mayo_b','bl_mayo_p']) if all(pd.notna(r[c]) for c in ['bl_mayo_s','bl_mayo_b','bl_mayo_p']) else None)
        pr=nearest(t['UC_baseline'],'date_cpy').iloc[0]
        partial['subscores']={n:number(pr[c]) for n,c in [('stool frequency','bl_mayo_s'),('rectal bleeding','bl_mayo_b'),('physician’s global assessment','bl_mayo_p')]}
        partial['usable'] &= partial['value'] is not None
        mes={SEGMENTS[s]:number(cp.iloc[-1]['mes_'+s]) for s in SEGMENTS}
        hist=t['UC_histo'].loc[lambda d:d.date_cpy==index].iloc[0]
        nancy={SEGMENTS[s]:number(hist['nancy_'+s]) for s in SEGMENTS}
        mx=lambda d: max((v for v in d.values() if v is not None),default=None)
        if mx(mes) is None:
            flags.append('MES is not recorded.')
        labs={}
        for item,name in [('crp','CRP'),('fc','Fecal calprotectin'),('alb','Albumin'),('hb','Hemoglobin')]:
            labs[item]=measurement(name,t['UC_lab'].loc[lambda d:d.lab_item==item],'lab_date',lambda r:number(r.lab_value))
            rows=nearest(t['UC_lab'].loc[lambda d:d.lab_item==item],'lab_date')
            labs[item]['unit']=str(rows.iloc[0].lab_unit) if not rows.empty else None
        meds=[]
        for _,r in t['UC_med'].sort_values('start_date').iterrows():
            if pd.isna(r.med_name) or pd.isna(r.start_date) or r.start_date>=index: continue
            meds.append(dict(name=str(r.med_name).strip(),dose=number(r.dose),frequency=FREQUENCY.get(str(r.interval).upper(),str(r.interval)),route=label('route',r.route),drug_class=label('med_class',r.med_class),start_date=date(r.start_date),end_date=date(r.end_date),years=round((index-r.start_date).days/365.25,1),weeks=round((index-r.start_date).days/7,1),elapsed_weeks=(index-r.start_date).days/7,current=pd.isna(r.end_date) or r.end_date>=index,cause_end=None if pd.isna(r.cause_end) else str(r.cause_end)))
        events=[]
        for _,r in t['UC_event'].sort_values('event_date').iterrows():
            if code(r.event)==1 and pd.notna(r.event_date) and r.event_date<index:
                events.append(dict(date=date(r.event_date),types=[label('event',r[c]) for c in ['event_type_1','event_type_2'] if pd.notna(r[c])]))
        total=partial['value']+mx(mes) if partial['usable'] and mx(mes) is not None else None
        s=dict(patient_id=pid,entered_date=date(entered),index_date=date(index),gap_days=int((entered-index).days),age=age(b.birthday,index),sex=label('sex',b.sex),age_at_onset=age(b.birthday,b.date_onset),disease_duration_years=None if pd.isna(b.date_onset) else round((index-b.date_onset).days/365.25,1),extent=label('extent',b.extent),smoking=label('smoking',b.smoking),family_history_crc={0:'no',1:'yes'}.get(code(b.family_hx_crc),'Not recorded'),psc={0:'no',1:'yes'}.get(code(b.psc),'Not recorded'),partial_mayo=partial,mes=dict(value=mx(mes),segments=mes,date=date(index)),nancy=dict(value=mx(nancy),segments=nancy,date=date(index)),labs=labs,current_medications=[m for m in meds if m['current']],past_medications=[m for m in meds if not m['current']],events=events,previous_colonoscopy=date(cp.iloc[-2].date_cpy) if len(cp)>1 else None,total_mayo=total,severity='not assessed' if total is None else 'remission' if total<=2 else 'mild' if total<=5 else 'moderate' if total<=10 else 'severe',flags=flags)
        compute_results(s)
        return s


def compute_results(s):
    p=s['partial_mayo']; labs=s['labs']; m=s['mes']['value']; n=s['nancy']['value']
    crp=labs['crp']['value'] if labs['crp']['usable'] else None
    fc=labs['fc']['value'] if labs['fc']['usable'] else None
    clinical='not assessed' if not p['usable'] else 'yes' if p['value']<=1 and p['subscores']['rectal bleeding']==0 else 'no'
    crp_level='not assessed' if crp is None else 'normal' if crp<.5 else 'mildly elevated' if crp<1 else 'elevated'
    fc_level='not assessed' if fc is None else 'within target' if fc<100 else 'grey zone' if fc<200 else 'above target'
    bio='no' if (crp is not None and crp>=1) or (fc is not None and fc>=200) else 'not assessed' if fc is None else 'yes (FC only)' if crp is None else 'yes' if crp<.5 else 'borderline'
    yes=lambda v:v in ['yes','yes (FC only)']
    endo='not assessed' if m is None else 'yes' if m==0 else 'no' if m>=2 else 'interim' if yes(clinical) and yes(bio) else 'no' if clinical=='no' or bio in ['no','borderline'] else 'not assessed'
    hist='not assessed' if n is None else 'yes' if n<=1 else 'no'
    s['remission']=dict(clinical=clinical,biochemical=bio,endoscopic=endo,histologic=hist)
    s['target_categories']=dict(clinical='actionable',biochemical='actionable',endoscopic='actionable',histologic='adjunctive')
    s['crp_level']=crp_level; s['fc_level']=fc_level
    s['discordance']=endo=='yes' and (crp_level=='elevated' or fc_level=='above target')
    s['treatment_target']='long-term' if endo=='yes' else 'intermediate-term' if yes(clinical) and yes(bio) else 'short-term' if yes(clinical) else 'none' if clinical=='no' else 'not assessed'
    if bio=='yes (FC only)': s['flags'].append('CRP is not usable; biochemical remission is based on fecal calprotectin alone.')
    if fc is None and crp is not None and crp<1: s['flags'].append('Fecal calprotectin is not usable; CRP alone cannot confirm biochemical remission.')
    if n is None:s['flags'].append('Histology is not available (no biopsy).')
    if s['discordance']:
        for key,title,above in [('crp','CRP',crp_level=='elevated'),('fc','Fecal calprotectin',fc_level=='above target')]:
            if above:
                v=labs[key]; g=v['gap_days']
                s['flags'].append(f'{title} was {v["value"]:g} {v["unit"]} on {v["date"]}, {abs(g)} days {"before" if g<0 else "after"} the index colonoscopy, and is above target although MES is 0.')
    alb=labs['alb']['value'] if labs['alb']['usable'] else None
    s['poor_prognostic_factors']={
      'Young age at diagnosis': None if s['age_at_onset'] is None else s['age_at_onset']<40,
      'Extensive colitis':s['extent']=='pancolitis','PSC':None if s['psc']=='Not recorded' else s['psc']=='yes',
      'Severe endoscopic activity':None if m is None else m==3,
      'Elevated CRP':None if crp is None else crp>1,'Low albumin':None if alb is None else alb<3.5,
      'Steroid use':any(v['drug_class']=='steroid' and v['name'].lower()!='cortiment mmx' for v in s['current_medications']+s['past_medications'])}
    current=s['current_medications']; candidates=[]
    if current:
        latest=max(v['start_date'] for v in current)
        candidates=[v for v in current if v['start_date']==latest]
    known=[v for v in candidates if v['name'].lower() in WINDOWS and (v['drug_class']!='5-ASA' or v['route']=='oral')]
    ranked=sorted(known,key=lambda v:(WINDOWS[v['name'].lower()][0][1],WINDOWS[v['name'].lower()][1][1]),reverse=True)
    chosen=ranked[0] if ranked else candidates[0] if len(candidates)==1 else None
    if len(ranked)>1 and WINDOWS[ranked[0]['name'].lower()][0][1]==WINDOWS[ranked[1]['name'].lower()][0][1] and WINDOWS[ranked[0]['name'].lower()][1][1]==WINDOWS[ranked[1]['name'].lower()][1][1]:chosen=None
    if len(candidates)>1:s['flags'].append('Same-day medications: '+', '.join(v['name'] for v in candidates)+'. '+('Index medication: '+chosen['name']+'.' if chosen else 'No unique expected time; the model judges.'))
    s['index_medication']=chosen; s['index_medication_candidates']=candidates
    decision='not assessed'; window=None; stage=None; reassess=None
    if current:
        if endo=='yes':decision='the model judges' if s['discordance'] else 'no adjustment'
        elif clinical=='not assessed':pass
        elif clinical=='no':stage=0
        elif bio=='not assessed':pass
        elif bio=='borderline':decision='the model judges'
        elif bio=='no':stage=1
        elif endo=='interim':decision='no adjustment'
        elif endo=='no':stage=2
        if stage is not None:
            if chosen is None or chosen['name'].lower() not in WINDOWS:decision='the model judges'
            else:
                window=(30,52) if stage==2 else WINDOWS[chosen['name'].lower()][stage]
                elapsed=chosen['elapsed_weeks']
                decision='continue and reassess' if elapsed<window[0] else 'the model judges' if elapsed<window[1] else 'adjust'
                if decision=='continue and reassess':reassess=[math.ceil(window[0]-elapsed),math.ceil(window[1]-elapsed)]
    s['adjustment']=dict(result=decision,stage=None if stage is None else ['clinical','biochemical','endoscopic'][stage],window_weeks=window,reassess_weeks=reassess,unmet_adjunctive_target=endo=='yes' and hist=='no' and not s['discordance'])
