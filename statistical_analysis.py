#!/usr/bin/env python3
"""Stage 1: paired replication diagnostics, without reading dynamic-method scores."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics as st
import sys

VERSION = '1.0-baseline'
SEED, BOOT, PERM = 42, 20_000, 100_000
TIE = 1e-8  # points on 0–100 scale
CONDITIONS = ('vanilla', 'nap_fixo', 'nap_antes', 'nap_depois', 'nap_chi')
CORPORA = ('arxiv', 'pubmed')
METRICS = ('rouge2_f1', 'rougeL_f1', 'bertscore_f1')
PAPER = {'arxiv': ((13.67,13.74),(31.32,32.09),(82.68,84.12)),
         'pubmed': ((16.14,16.44),(34.21,35.30),(85.21,85.18))}
PAPER_URL = 'https://arxiv.org/pdf/2505.22950v2'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def key(row):
    return row['dataset'], int(row['doc_id']), row['condition']


def load(run, mode):
    ev = run / 'evaluation_v2'
    paths = [run/'run_manifest.json', ev/'scope.json', ev/'evaluation_manifest.json', ev/'per_document.csv']
    rm, scope, em = map(read, paths[:3])
    require(scope['schema']=='evaluation-v2.0' and scope['limit'] is None and em['smoke'] is False, 'Use a complete evaluation, not a smoke test.')
    require(scope['run_manifest_sha256']==sha(paths[0]), 'Run manifest mismatch.')
    require(em['scale']=='0–1', 'Unexpected score scale.')
    cfg = rm['config']
    require(set(cfg['conditions'])==set(CONDITIONS) and len(cfg['conditions'])==5, 'Unexpected conditions.')
    require(cfg['model']=='meta-llama-3.1-70b-instruct', 'Unexpected generator model.')
    for field, val in {'temperature':0,'top_p':1,'max_tokens':100,'k':7,'structured_output':False,'protocol':'paper_v2_appendix_a'}.items():
        require(cfg.get(field)==val, f'Unexpected generation setting: {field}')
    cohort = [(d,int(i)) for d,i in rm['cohort']]
    require(len(set(cohort))==len(cohort) and set(d for d,i in cohort)==set(CORPORA), 'Unexpected cohort.')
    per_corpus = 10 if mode=='pilot' else 200
    require(all(sum(d==ds for d,i in cohort)==per_corpus for ds in CORPORA), f'Expected {per_corpus} documents per corpus in {mode} mode.')
    expected = {(d,i,c) for d,i in cohort for c in CONDITIONS}
    missing_list = [(d,int(i),c) for d,i,c in em['missing_or_failed']]
    missing = set(missing_list)
    require(len(missing_list)==len(missing) and missing<=expected, 'Invalid missing job list.')
    require(em['expected_jobs']==len(expected) and em['valid_inference_jobs']==len(expected-missing) and em['selected_jobs']==len(expected-missing), 'Inconsistent evaluation job counts.')
    for family in ('rouge','bertscore'):
        p = em['protocols'][family]
        require(p['schema']=='evaluation-v2.0' and p['metric']==family and p['data_sha256']==rm['data_sha256'] and p['scale']=='0–1', f'Incompatible {family} protocol.')
    require(em['protocols']['rouge']['stemming'] is True, 'Unexpected ROUGE stemming.')
    p=em['protocols']['bertscore']
    require(all(p.get(k)==v for k,v in {'model':'roberta-large','layer':17,'idf':False,'rescale':False,'tokenizer_limit':512,'truncation':'right'}.items()), 'Unexpected BERTScore protocol.')
    rows={}; seen=set()
    with paths[3].open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            k=key(row)
            require(k not in seen, f'Duplicate job: {k}')
            seen.add(k)
            if k[2] not in ('vanilla','nap_fixo'):
                continue  # deliberately do not interpret dynamic metrics
            require(row['model']==cfg['model'], f'Unexpected model in {k}')
            if k[2]=='nap_fixo':
                require(math.isclose(float(row['theta']), {'arxiv':.6,'pubmed':.7}[k[0]],rel_tol=0,abs_tol=1e-10), f'Wrong fixed threshold: {k}')
            for m in METRICS:
                x=float(row[m])
                require(math.isfinite(x) and 0<=x<=1, f'Invalid or missing score: {k}, {m}')
                row[m]=100*x
            rows[k]=row
    require(seen==expected-missing, 'CSV keys differ from valid inference manifest.')
    return cohort, rows, missing, {str(p.relative_to(run)):sha(p) for p in paths}


def percentile(sorted_values, q):
    pos=(len(sorted_values)-1)*q
    lo=int(pos); hi=min(lo+1,len(sorted_values)-1)
    return sorted_values[lo]+(pos-lo)*(sorted_values[hi]-sorted_values[lo])


def bootstrap(d, count=BOOT):
    if len(d)<2: return None,None
    rng=random.Random(SEED); n=len(d)
    draws=sorted(sum(rng.choices(d,k=n))/n for _ in range(count))
    return percentile(draws,.025),percentile(draws,.975)


def permutation(d, count=PERM):
    n=len(d)
    if n<2: return None,'not_estimable',0
    obs=abs(sum(d)); eps=1e-12*max(1.0,sum(abs(x) for x in d))
    if n<=15:
        extreme=sum(abs(sum(s*x for s,x in zip(signs,d)))>=obs-eps for signs in itertools.product((-1,1),repeat=n))
        return extreme/(2**n),'exact',2**n
    rng=random.Random(SEED); total=sum(d); extreme=0
    for _ in range(count):
        bits=rng.getrandbits(n)
        t=2*sum(x for i,x in enumerate(d) if (bits>>i)&1)-total
        extreme+=abs(t)>=obs-eps
    return (extreme+1)/(count+1),'monte_carlo_plus_one',count


def summarize(a,b):
    n=len(a); require(n==len(b) and n>0,'No valid pairs.')
    d=[y-x for x,y in zip(a,b)]; avg=st.mean(d)
    sd=st.stdev(d) if n>1 else None
    lo,hi=bootstrap(d); p,method,reps=permutation(d)
    return dict(n_pairs=n,vanilla_mean=st.mean(a),nap_fixo_mean=st.mean(b),delta=avg,median_delta=st.median(d),sd_delta=sd,cohen_dz=avg/sd if sd else None,ci95_low=lo,ci95_high=hi,p_raw=p,permutation=method,permutations=reps,wins=sum(x>TIE for x in d),ties=sum(abs(x)<=TIE for x in d),losses=sum(x<-TIE for x in d))


def analyze(cohort,rows):
    results=[]; details=[]; coverage=[]
    for ds in CORPORA:
        docs=sorted(i for d,i in cohort if d==ds)
        ids=[i for i in docs if all((ds,i,c) in rows for c in ('vanilla','nap_fixo'))]
        coverage.append(dict(dataset=ds,expected_documents=len(docs),valid_vanilla=sum((ds,i,'vanilla') in rows for i in docs),valid_nap_fixo=sum((ds,i,'nap_fixo') in rows for i in docs),paired=len(ids),excluded_doc_ids=[i for i in docs if i not in ids]))
        for m,(pa,pb) in zip(METRICS,PAPER[ds]):
            a=[rows[ds,i,'vanilla'][m] for i in ids]; b=[rows[ds,i,'nap_fixo'][m] for i in ids]
            r=summarize(a,b); pd=pb-pa
            results.append(dict(dataset=ds,metric=m,**r,paper_vanilla=pa,paper_nap_fixo=pb,paper_delta=pd,error_vanilla=r['vanilla_mean']-pa,error_nap_fixo=r['nap_fixo_mean']-pb,error_delta=r['delta']-pd,paper_delta_in_own_ci=None if r['ci95_low'] is None else r['ci95_low']<=pd<=r['ci95_high']))
            details.extend(dict(dataset=ds,doc_id=i,metric=m,vanilla=x,nap_fixo=y,delta=y-x) for i,x,y in zip(ids,a,b))
    return results,details,coverage


def write_csv(path,rows):
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--mode',choices=('pilot','full'),required=True)
    args=ap.parse_args()
    cohort,rows,missing,hashes=load(args.run_dir,args.mode)
    results,details,coverage=analyze(cohort,rows)
    out=args.run_dir/'statistical_analysis'/'replication_v1'
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'baseline_comparison.csv',results)
    write_csv(out/'paired_differences.csv',details)
    manifest=dict(version=VERSION,mode=args.mode,source=PAPER_URL,table=2,scale='0–100 points',seed=SEED,bootstrap=BOOT,monte_carlo=PERM,tie_tolerance=TIE,ci='individual percentile 95%',p_values='raw only; do not claim significance before Holm across planned family',coverage=coverage,input_sha256=hashes,script_sha256=sha(Path(__file__)),python=sys.version,review_status='pending_manual_review',limitations='Paper uncertainty and sample identity unknown; no automatic equivalence or acceptance decision.')
    tmp=out/'analysis_manifest.json.tmp';tmp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(out/'analysis_manifest.json')
    print('REPLICATION DIAGNOSTICS |',args.mode,'| 0–100 points')
    for r in results:
        print(f"{r['dataset']:7} {r['metric']:15} n={r['n_pairs']:3} local delta={r['delta']:+.3f} paper delta={r['paper_delta']:+.2f} gap={r['error_delta']:+.3f}")
    print('Manual review required; no automatic pass/fail. Raw p-values only.')
    print(out)

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError,TypeError) as exc:
        sys.exit(f'Analysis refused: {exc}')
