#!/usr/bin/env python3
"""Planned extension analysis; preserves statistical_analysis.py (replication)."""
import argparse, csv, hashlib, io, itertools, json, math, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np

SEED, BOOT, PERM, TIE = 42, 20000, 100000, 1e-8
CORPORA = ('arxiv','pubmed')
CONDS = ('vanilla','nap_fixo','nap_antes','nap_depois','nap_chi')
CONTRASTS = ((0,1),(1,2),(1,3),(1,4),(2,3))
FAMILIES = {'primary':('rouge2_f1','rougeL_f1','bertscore_f1'), 'complementary':('rougeLsum_punkt_f1','bertscore_full_f1')}
METRICS = sum(FAMILIES.values(),())
FILES = ('scope.json','evaluation_manifest.json','per_document.csv')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def load(raw, rm_raw=None):
    scope, em = (json.loads(raw[f]) for f in FILES[:2])
    require(scope['schema']=='evaluation-v2.0' and scope['limit'] is None and em['smoke'] is False and em['scale']=='0–1','Invalid evaluation scope')
    expected={(ds,i,c) for ds in CORPORA for i in range(200) for c in CONDS}
    ml=[(ds,int(i),c) for ds,i,c in em['missing_or_failed']]; missing=set(ml)
    require(len(ml)==len(missing) and missing<=expected,'Invalid missing jobs')
    n=len(expected-missing)
    require(em['expected_jobs']==2000 and em['selected_jobs']==em['valid_inference_jobs']==n,'Invalid counts')
    if rm_raw is not None:
        require(sha(rm_raw)==scope['run_manifest_sha256'],'Run manifest hash mismatch')
        rm=json.loads(rm_raw); cfg=rm['config']
        require(len(rm['cohort'])==400 and {(d,int(i)) for d,i in rm['cohort']}=={(d,i) for d,i,c in expected},'Unexpected cohort')
        require(len(cfg['conditions'])==5 and set(cfg['conditions'])==set(CONDS),'Unexpected conditions')
        for k,v in {'model':'meta-llama-3.1-70b-instruct','temperature':0,'top_p':1,'max_tokens':100,'k':7,'structured_output':False,'protocol':'paper_v2_appendix_a'}.items(): require(cfg.get(k)==v,'Unexpected setting '+k)
    p=em['protocols']
    for f in ('rouge','bertscore','bertscore_full'):
        q=p[f]; cov=em['metric_coverage'][f]
        require(q['schema']=='evaluation-v2.0' and q['metric']==f and q['scale']=='0–1' and q['data_sha256']==p['rouge']['data_sha256'],'Protocol mismatch '+f)
        require(cov['completed']==n and cov['pending']==0,'Incomplete metrics '+f)
        if rm_raw is not None: require(q['data_sha256']==rm['data_sha256'],'Data hash mismatch')
    require(p['rouge']['stemming'] is True and 'rougeLsum_punkt_f1' in p['rouge']['fields'],'ROUGE protocol mismatch')
    for f in ('bertscore','bertscore_full'):
        require(all(p[f].get(k)==v for k,v in {'model':'roberta-large','layer':17,'idf':False,'rescale':False,'tokenizer_limit':512,'chunk_size':510}.items()),'BERTScore protocol mismatch '+f)
    require(p['bertscore']['truncation']=='right' and p['bertscore_full']['overlap']==0 and p['bertscore_full']['alignment']=='global greedy_cos_idf' and p['bertscore']['model_revision']==p['bertscore_full']['model_revision'],'BERTScore alignment/revision mismatch')
    rows={}
    for r in csv.DictReader(io.StringIO(raw['per_document.csv'].decode())):
        k=(r['dataset'],int(r['doc_id']),r['condition'])
        require(k not in rows and k in expected-missing,'Invalid/duplicate key '+str(k))
        require(r['model']=='meta-llama-3.1-70b-instruct','Wrong model')
        if k[2]=='nap_fixo': require(math.isclose(float(r['theta']),{'arxiv':.6,'pubmed':.7}[k[0]],abs_tol=1e-10,rel_tol=0),'Wrong fixed threshold')
        scores={m:float(r[m]) for m in METRICS}
        require(all(math.isfinite(x) and 0<=x<=1 for x in scores.values()),'Invalid score '+str(k))
        rows[k]={m:100*x for m,x in scores.items()}
    require(set(rows)==expected-missing,'CSV keys mismatch')
    return rows,missing,scope,em

def holm(ps):
    require(all(p is None or (math.isfinite(p) and 0<=p<=1) for p in ps),'Invalid p')
    out=[None]*len(ps); prev=0.
    for j,i in enumerate(sorted(range(len(ps)),key=lambda i:1 if ps[i] is None else ps[i])):
        prev=max(prev,min(1.,(len(ps)-j)*(1 if ps[i] is None else ps[i])))
        if ps[i] is not None: out[i]=prev
    return out

def resample(d,boot=BOOT,perm=PERM):
    n=len(d)
    if n<2: return None,None,None,'not_estimable',0
    rng=np.random.default_rng(SEED); means=[]
    for s in range(0,boot,1024): means.append(d[rng.integers(0,n,size=(min(1024,boot-s),n))].mean(axis=1))
    lo,hi=np.quantile(np.concatenate(means),[.025,.975],method='linear')
    obs=abs(d.sum()); eps=1e-12*max(1.,np.abs(d).sum())
    if n<=15:
        extreme=sum(abs(sum(s*x for s,x in zip(signs,d)))>=obs-eps for signs in itertools.product((-1,1),repeat=n)); p=extreme/2**n; method='exact'; reps=2**n
    else:
        rng=np.random.default_rng(SEED); extreme=0
        for s in range(0,perm,2048):
            signs=rng.integers(0,2,size=(min(2048,perm-s),n),dtype=np.int8)*2-1
            extreme+=int((np.abs((signs*d).sum(axis=1))>=obs-eps).sum())
        p=(extreme+1)/(perm+1); method='monte_carlo_plus_one'; reps=perm
    return float(lo),float(hi),float(p),method,reps

def summarize(a,b,boot=BOOT,perm=PERM):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float); require(a.shape==b.shape and a.ndim==1,'Invalid pairs')
    d=b-a; n=len(d); avg=float(d.mean()) if n else None; sd=float(d.std(ddof=1)) if n>1 else None
    lo,hi,p,method,reps=resample(d,boot,perm); m2=float(np.mean((d-avg)**2)) if n else 0
    skew=float(np.sqrt(n*(n-1))/(n-2)*np.mean((d-avg)**3)/m2**1.5) if n>2 and m2>0 else None
    return dict(n_pairs=n,mean_a=float(a.mean()) if n else None,mean_b=float(b.mean()) if n else None,delta=avg,median_delta=float(np.median(d)) if n else None,sd_delta=sd,cohen_dz=avg/sd if sd else None,skewness=skew,ci95_low=lo,ci95_high=hi,p_raw=p,permutation=method,permutations=reps,wins=int((d>TIE).sum()),ties=int((np.abs(d)<=TIE).sum()),losses=int((d<-TIE).sum()))

def analyze(rows,boot=BOOT,perm=PERM,progress=False):
    results=[]; details=[]; coverage=[]; cache={}
    for ds in CORPORA:
        common=[i for i in range(200) if all((ds,i,c) in rows for c in CONDS)]
        coverage.append(dict(dataset=ds,expected=200,common=len(common),excluded_doc_ids=[i for i in range(200) if i not in common],valid_by_condition={c:sum((ds,i,c) in rows for i in range(200)) for c in CONDS}))
        for cohort in ('common','pairwise'):
            for family,metrics in FAMILIES.items():
                for i,j in CONTRASTS:
                    ca,cb=CONDS[i],CONDS[j]; ids=common if cohort=='common' else [i for i in range(200) if (ds,i,ca) in rows and (ds,i,cb) in rows]
                    for m in metrics:
                        a=[rows[ds,i,ca][m] for i in ids]; b=[rows[ds,i,cb][m] for i in ids]; k=(ds,ca,cb,m,tuple(ids))
                        if k not in cache: cache[k]=summarize(a,b,boot,perm)
                        base=dict(dataset=ds,cohort=cohort,family=family,condition_a=ca,condition_b=cb,metric=m)
                        results.append(dict(base,**cache[k],p_holm=None,reject_holm=None))
                        details.extend(dict(base,doc_id=i,score_a=x,score_b=y,delta=y-x) for i,x,y in zip(ids,a,b))
                    if progress: print(ds,cohort,family,cb,'-',ca,'n=',len(ids),flush=True)
    for cohort in ('common','pairwise'):
        for family,metrics in FAMILIES.items():
            group=[r for r in results if r['cohort']==cohort and r['family']==family]
            require(len(group)==10*len(metrics),'Wrong family size')
            for r,p in zip(group,holm([r['p_raw'] for r in group])): r['p_holm']=p; r['reject_holm']=None if p is None else p<=.05
    return results,details,coverage

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__); src=ap.add_mutually_exclusive_group(required=True); src.add_argument('--run-dir',type=Path); src.add_argument('--evaluation-zip',type=Path); ap.add_argument('--output',type=Path); args=ap.parse_args()
    if args.run_dir:
        run=args.run_dir; raw={f:(run/'evaluation_v2'/f).read_bytes() for f in FILES}; rm=(run/'run_manifest.json').read_bytes(); out=args.output or run/'statistical_analysis'/'extension_v1'; status='run_manifest_verified'
    else:
        require(args.output is not None,'--output required with archive'); out=args.output; rm=None; status='evaluation_archive_only'
        with ZipFile(args.evaluation_zip) as z:
            raw={}
            for f in FILES:
                names=[x for x in z.namelist() if x.endswith('/evaluation_v2/'+f)]; require(len(names)==1,'Missing/ambiguous '+f); raw[f]=z.read(names[0])
    rows,missing,scope,em=load(raw,rm)
    require(not out.exists() or not any(out.iterdir()),'Output nonempty; choose new --output')
    results,details,coverage=analyze(rows,progress=True); out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'contrasts.csv',results)
    if details: write_csv(out/'paired_differences.csv',details)
    fields=('dataset','family','condition_a','condition_b','metric'); pair={tuple(r[f] for f in fields):r for r in results if r['cohort']=='pairwise'}; sensitivity=[]
    for r in results:
        if r['cohort']!='common': continue
        k=tuple(r[f] for f in fields); q=pair[k]; a,b=r['delta'],q['delta']
        sensitivity.append(dict(zip(fields,k),n_common=r['n_pairs'],n_pairwise=q['n_pairs'],delta_common=a,delta_pairwise=b,shift=None if a is None or b is None else b-a,sign_reversal=None if a is None or b is None else a*b<0,p_holm_common=r['p_holm'],p_holm_pairwise=q['p_holm']))
    write_csv(out/'cohort_sensitivity.csv',sensitivity)
    manifest=dict(version='1.0-extension',verification=status,scale='0–100 points',seed=SEED,rng='NumPy PCG64; reset per statistic and contrast',bootstrap=BOOT,monte_carlo=PERM,alpha=.05,tie_tolerance=TIE,ci='individual percentile 95%',families={'primary':30,'complementary':20},coverage=coverage,missing_or_failed=sorted(missing),protocols=em['protocols'],input_sha256={k:sha(v) for k,v in raw.items()},run_manifest_sha256=scope['run_manifest_sha256'],script_sha256=sha(Path(__file__).read_bytes()),numpy=np.__version__,python=sys.version,limitations=['Complete cases; size-associated missingness','One inference per condition; variability not isolated','Sign flip assumes independent documents and sign symmetry under null','Complementary and pairwise analyses exploratory','Archive mode does not independently verify run manifest/raw jobs'],output_sha256={p.name:sha(p.read_bytes()) for p in out.glob('*.csv')})
    (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for cohort in ('common','pairwise'):
        for family in FAMILIES:
            rs=[r for r in results if r['cohort']==cohort and r['family']==family]; print(cohort,family,sum(r['reject_holm'] is True for r in rs),'/',len(rs),'Holm rejections')
    print(out)
if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError,TypeError) as exc: sys.exit(f'Analysis refused: {exc}')
