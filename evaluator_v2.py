#!/usr/bin/env python3
"""Independent, resumable ROUGE and BERTScore evaluation of StrucSum inference runs."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import statistics
import time
from collections import defaultdict, OrderedDict
from importlib.metadata import version
from pathlib import Path

METRICS = ('rouge', 'bertscore', 'bertscore_full')
FIELDS = {
    'rouge': [f'{m}_{s}' for m in ('rouge2', 'rougeL', 'rougeLsum_punkt', 'rougeLsum_nodes') for s in ('precision', 'recall', 'f1')],
    'bertscore': [f'bertscore_{s}' for s in ('precision', 'recall', 'f1')],
    'bertscore_full': [f'bertscore_full_{s}' for s in ('precision', 'recall', 'f1')],
}
PINS = {'rouge-score':'0.1.2','nltk':'3.9.1','bert-score':'0.3.13','transformers':'4.33.3'}


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',',':')).encode()).hexdigest()


def atomic_json(p, obj):
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, p)


def write_csv(p, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)


def load_run(run):
    manifest = read(run/'run_manifest.json')
    cfg = manifest['config']
    data = Path(cfg['data_dir'])
    for name, expected_hash in manifest['data_sha256'].items():
        if sha(data/name)!=expected_hash:
            raise ValueError(f'Changed source: {data/name}')
    docs = {}
    for line in (data/'documents.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        d = json.loads(line); k = (d['dataset'],int(d['doc_id']))
        if k in docs: raise ValueError(f'Duplicate document: {k}')
        docs[k] = d
    conditions = tuple(cfg['conditions'])
    if not conditions or len(set(conditions))!=len(conditions): raise ValueError('Invalid conditions')
    expected = {(ds,int(doc),c) for ds,doc in manifest['cohort'] for c in conditions}
    jobs={}; seen=set(); failed={}
    for p in sorted((run/'jobs').glob('*/result.json')):
        r=read(p); k=(r['dataset'],int(r['doc_id']),r['condition'])
        if k not in expected or k in seen: raise ValueError(f'Unexpected or duplicate job: {k}')
        seen.add(k)
        if r['status']!='ok':
            failed[k]=str(r.get('error',r['status'])); continue
        d=docs[k[:2]]; ids=sorted(r['selected_ids'])
        if not ids or len(set(ids))!=len(ids) or any(type(i) is not int or not 1<=i<=len(d['sentences']) for i in ids):
            raise ValueError(f'Invalid selected IDs: {k}')
        nodes=[d['sentences'][i-1] for i in ids]
        if ' '.join(nodes)!=r['summary']: raise ValueError(f'Summary mismatch: {k}')
        if not r['summary'].strip() or not d['reference'].strip(): raise ValueError(f'Empty input: {k}')
        if r.get('n_selected',len(ids))!=len(ids): raise ValueError(f'Invalid n_selected: {k}')
        jobs[k]={'result':r,'nodes':nodes,'reference':d['reference'],'summary':r['summary'],'sha256':sha(p)}
    return manifest, expected, jobs, failed


def check_versions(names):
    versions={n:version(n) for n in names}
    for n,v in versions.items():
        if n in PINS and v!=PINS[n]: raise ValueError(f'{n}={v}; audited version is {PINS[n]}')
    return versions


def protocol(metric,a,manifest):
    p={'schema':'evaluation-v2.0','metric':metric,'script_sha256':sha(Path(__file__)),
       'data_sha256':manifest['data_sha256'],'scale':'0–1','fields':FIELDS[metric]}
    if metric=='rouge':
        p.update(versions=check_versions(['rouge-score','nltk']),stemming=True,
                 segmentation='global LCS; English Punkt for Lsum; selected nodes for Lsum_nodes')
        import nltk
        # Hash the actual Punkt tables, not merely the package version.
        root=nltk.data.find('tokenizers/punkt_tab/english/')
        p['punkt_sha256']={n:hashlib.sha256(root.join(n).open().read()).hexdigest() for n in ('abbrev_types.txt','collocations.tab','ortho_context.tab','sent_starters.txt')}
    else:
        p.update(versions=check_versions(['bert-score','transformers','torch','huggingface-hub']),
                 model='roberta-large',layer=17,idf=False,rescale=False,use_fast=False,
                 tokenizer_limit=512,chunk_size=510,device=a.device,threads=a.threads,
                 dtype='float32',batch_size=1,truncation='right')
        # Resolve the cached immutable model revision used by transformers 4.33.
        from transformers.utils.hub import cached_file, extract_commit_hash
        config_path=cached_file('roberta-large','config.json')
        commit=extract_commit_hash(config_path,None)
        if not commit: raise ValueError('Cannot identify cached RoBERTa revision')
        p['model_revision']=commit
        if metric=='bertscore_full':
            p.update(overlap=0,alignment='global greedy_cos_idf',special_policy='keep only first BOS and last EOS, zero weight, eligible for alignment')
    return p


class Rouge:
    def __init__(self):
        from rouge_score import rouge_scorer
        from nltk.tokenize import sent_tokenize
        self.scorer=rouge_scorer.RougeScorer(['rouge2','rougeL','rougeLsum'],use_stemmer=True)
        self.lines=lambda text:'\n'.join(sent_tokenize(text,language='english'))
    def score(self,j):
        r,c=j['reference'],j['summary']
        base=self.scorer.score(r,c)
        scores={'rouge2':base['rouge2'],'rougeL':base['rougeL'],
                'rougeLsum_punkt':self.scorer.score(self.lines(r),self.lines(c))['rougeLsum'],
                'rougeLsum_nodes':self.scorer.score(self.lines(r),'\n'.join(n.replace('\n',' ') for n in j['nodes']))['rougeLsum']}
        return {f'{m}_{s}':float(v) for m,x in scores.items() for s,v in [('precision',x.precision),('recall',x.recall),('f1',x.fmeasure)]},{}


class Bert:
    def __init__(self,a):
        import torch
        from bert_score.utils import get_model,get_tokenizer,sent_encode,bert_cos_score_idf,greedy_cos_idf
        self.torch=torch; self.sent_encode=sent_encode; self.standard=bert_cos_score_idf; self.greedy=greedy_cos_idf
        self.device=a.device; self.cache_size=a.embedding_cache
        torch.set_num_threads(a.threads)
        self.tok=get_tokenizer('roberta-large',use_fast=False)
        t=self.tok
        if t.model_max_length!=512 or t.num_special_tokens_to_add(pair=False)!=2 or t.truncation_side!='right':
            raise ValueError('Unexpected tokenizer configuration')
        self.weights=defaultdict(lambda:1.0,{t.cls_token_id:0.,t.sep_token_id:0.})
        print('Loading RoBERTa-large, layer 17...',flush=True)
        self.model=get_model('roberta-large',17,False).to(a.device).eval()
        self.cache=OrderedDict()
    def full_ids(self,text):
        t=self.tok; limit=t.model_max_length
        try:
            t.model_max_length=max(limit,len(text.encode('utf-8'))+16)
            ids=self.sent_encode(t,text)
        finally: t.model_max_length=limit
        if len(ids)<3 or ids[0]!=t.cls_token_id or ids[-1]!=t.sep_token_id: raise ValueError('Unexpected or empty token sequence')
        if self.sent_encode(t,text)!=[ids[0]]+ids[1:-1][:510]+[ids[-1]]: raise ValueError('Prefix mismatch')
        return ids
    def embed(self,ids):
        key=tuple(ids)
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        torch=self.torch
        # Slicing must not include the original EOS in the final content block.
        parts=[ids[1:-1][i:i+510] for i in range(0,len(ids)-2,510)]
        vecs=[]
        for i,part in enumerate(parts):
            x=torch.tensor([[ids[0],*part,ids[-1]]],device=self.device)
            with torch.inference_mode():
                h=self.model(input_ids=x,attention_mask=torch.ones_like(x))[0][0].cpu()
            vecs.append(h[0 if i==0 else 1:len(h) if i==len(parts)-1 else -1])
        e=torch.cat(vecs).clone()
        if len(e)!=len(ids): raise ValueError('Coverage mismatch')
        if self.cache_size:
            self.cache[key]=e
            while len(self.cache)>self.cache_size: self.cache.popitem(last=False)
        return e
    def score(self,j,metric):
        c,r=j['summary'],j['reference']; ci,ri=self.full_ids(c),self.full_ids(r)
        diag={}
        for label,ids in [('summary',ci),('reference',ri)]:
            n=len(ids)-2; used=min(n,510)
            diag.update({f'{label}_tokens_full':n,f'{label}_tokens_standard':used,
                         f'{label}_truncated':n>510,f'{label}_discarded_fraction':(n-used)/n,
                         f'{label}_segments':math.ceil(n/510)})
        if metric=='bertscore':
            with self.torch.inference_mode():
                vals=self.standard(self.model,[r],[c],self.tok,self.weights,device=self.device,batch_size=1,all_layers=False).cpu()[0].tolist()
        else:
            torch=self.torch; ce,re=self.embed(ci),self.embed(ri)
            def args(e,ids):
                return e.unsqueeze(0),torch.ones((1,len(ids))),torch.tensor([[self.weights[i] for i in ids]],dtype=torch.float32)
            with torch.inference_mode():
                # greedy_cos_idf normalizes embeddings in place. Clone cached tensors.
                p,rr,f=self.greedy(*args(re.clone(),ri),*args(ce.clone(),ci))
            vals=[float(t.item()) for t in (p,rr,f)]
        return dict(zip(FIELDS[metric],vals)),diag


def key_name(k):
    # Dataset and condition come from the manifest; use a digest for safe filenames.
    return digest(list(k))


def compatible_record(path,k,j,meta,metric):
    if not path.exists(): return None
    row=read(path)
    if row.get('key')!=list(k) or row.get('job_sha256')!=j['sha256'] or row.get('protocol_sha256')!=digest(meta): return None
    vals=row.get('scores',{})
    if set(vals)!=set(FIELDS[metric]) or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in vals.values()):
        raise ValueError(f'Invalid cached scores: {path}')
    return row


def evaluate_metric(metric,a,manifest,jobs,keys,out,engines):
    d=out/metric; d.mkdir(exist_ok=True); pairs=d/'pairs'; pairs.mkdir(exist_ok=True)
    meta=protocol(metric,a,manifest); mp=d/'protocol.json'
    if mp.exists() and read(mp)!=meta: raise ValueError(f'Protocol changed: {mp}; use a new --output-dir (do not mix protocols)')
    if not mp.exists(): atomic_json(mp,meta)
    hits=0; start=time.monotonic()
    for i,k in enumerate(keys,1):
        j=jobs[k]; p=pairs/(key_name(k)+'.json')
        old=compatible_record(p,k,j,meta,metric)
        if old is not None: hits+=1; state='cached'
        else:
            tick=time.monotonic()
            try:
                kind='rouge' if metric=='rouge' else 'bert'
                if kind not in engines: engines[kind]=Rouge() if kind=='rouge' else Bert(a)
                engine=engines[kind]
                vals,diag=engine.score(j) if kind=='rouge' else engine.score(j,metric)
                if set(vals)!=set(FIELDS[metric]) or not all(math.isfinite(v) for v in vals.values()): raise ValueError('Invalid scores')
                atomic_json(p,dict(key=list(k),job_sha256=j['sha256'],protocol_sha256=digest(meta),scores=vals,diagnostics=diag,seconds=time.monotonic()-tick))
                err=pairs/(key_name(k)+'.error.json')
                if err.exists(): err.unlink()
                state='ok'
            except Exception as exc:
                atomic_json(pairs/(key_name(k)+'.error.json'),dict(key=list(k),job_sha256=j['sha256'],protocol_sha256=digest(meta),error=repr(exc)))
                print(f'[{metric} {i}/{len(keys)}] {k} ERROR: {exc}',flush=True)
                raise  # fail fast; completed pairs remain on disk
        elapsed=time.monotonic()-start
        print(f'[{metric} {i}/{len(keys)}] {k} {state} | elapsed {elapsed:.1f}s',flush=True)
    print(f'{metric}: {len(keys)} complete ({hits} reused)',flush=True)


def report(out,manifest,expected,jobs,failed,keys,smoke):
    rows={}; coverage={}; protocols={}
    conditions=manifest['config']['conditions']
    for k in keys:
        j=jobs[k]; r=j['result']; rows[k]=dict(dataset=k[0],doc_id=k[1],condition=k[2],theta=r.get('theta'),model=r.get('model'),n_selected=len(j['nodes']),summary_words=len(j['summary'].split()),reference_words=len(j['reference'].split()),prompt_tokens=r.get('prompt_tokens'),completion_tokens=r.get('completion_tokens'),seconds=r.get('seconds'))
    for metric in METRICS:
        d=out/metric; mp=d/'protocol.json'
        if not mp.exists(): continue
        meta=read(mp)
        if meta.get('script_sha256')!=sha(Path(__file__)) or meta.get('data_sha256')!=manifest['data_sha256'] or meta.get('metric')!=metric:
            raise ValueError(f'Incompatible protocol in {mp}')
        protocols[metric]=meta; valid=set()
        for k in keys:
            r=compatible_record(d/'pairs'/(key_name(k)+'.json'),k,jobs[k],meta,metric)
            if r is None: continue
            rows[k].update(r['scores'])
            for name,val in r['diagnostics'].items():
                if name in rows[k] and rows[k][name]!=val: raise ValueError(f'Diagnostic mismatch {k}: {name}')
                rows[k][name]=val
            valid.add(k)
        coverage[metric]=valid
    write_csv(out/'per_document.csv',list(rows.values()))
    ag=[]; paired=[]
    for metric,valid in coverage.items():
        complete={k[:2] for k in valid if all((*k[:2],c) in valid for c in conditions)}
        for cohort,subset in [('available',valid),('complete',{k for k in valid if k[:2] in complete})]:
            for ds,c in sorted({(k[0],k[2]) for k in subset}):
                group=[rows[k] for k in sorted(subset) if k[0]==ds and k[2]==c]
                for field in FIELDS[metric]:
                    vals=[r[field] for r in group]
                    ag.append(dict(metric=field,cohort=cohort,dataset=ds,condition=c,n=len(vals),mean=statistics.mean(vals),std=statistics.stdev(vals) if len(vals)>1 else None))
            for k in sorted(subset):
                base=(*k[:2],'nap_fixo')
                if k[2]=='nap_fixo' or base not in subset: continue
                for field in FIELDS[metric]:
                    paired.append(dict(metric=field,cohort=cohort,dataset=k[0],doc_id=k[1],condition=k[2],baseline='nap_fixo',delta=rows[k][field]-rows[base][field]))
    write_csv(out/'aggregate.csv',ag,['metric','cohort','dataset','condition','n','mean','std'])
    write_csv(out/'paired_vs_nap_fixo.csv',paired,['metric','cohort','dataset','doc_id','condition','baseline','delta'])
    pg=defaultdict(list)
    for r in paired: pg[tuple(r[k] for k in ('metric','cohort','dataset','condition','baseline'))].append(r['delta'])
    pa=[dict(zip(('metric','cohort','dataset','condition','baseline'),k),n=len(v),mean_delta=statistics.mean(v),std_delta=statistics.stdev(v) if len(v)>1 else None) for k,v in sorted(pg.items())]
    write_csv(out/'paired_aggregate.csv',pa,['metric','cohort','dataset','condition','baseline','n','mean_delta','std_delta'])
    meta=dict(scale='0–1',smoke=smoke,expected_jobs=len(expected),valid_inference_jobs=len(jobs),selected_jobs=len(keys),missing_or_failed=sorted(expected-set(jobs)),failed=[dict(key=list(k),error=v) for k,v in sorted(failed.items())],metric_coverage={m:dict(completed=len(v),pending=len(keys)-len(v),complete_documents=len({k[:2] for k in v if all((*k[:2],c) in v for c in conditions)})) for m,v in coverage.items()},protocols=protocols)
    atomic_json(out/'evaluation_manifest.json',meta)
    print(json.dumps({k:v for k,v in meta.items() if k not in ('protocols','failed','missing_or_failed')},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True); p.add_argument('--metrics',nargs='+',choices=METRICS,default=['rouge'])
    p.add_argument('--device',default='cpu'); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--embedding-cache',type=int,default=16,help='Maximum full-coverage embedding tensors retained in RAM (0 disables)')
    p.add_argument('--limit',type=int); p.add_argument('--output-dir'); p.add_argument('--validate-only',action='store_true'); p.add_argument('--report-only',action='store_true')
    a=p.parse_args()
    if a.threads<1 or a.embedding_cache<0 or (a.limit is not None and a.limit<1): p.error('Invalid numeric options')
    if a.validate_only and a.report_only: p.error('Choose one mode')
    run=Path(a.run_dir); manifest,expected,jobs,failed=load_run(run)
    print(f'Integrity OK: {len(jobs)}/{len(expected)} valid inference jobs; {len(failed)} recorded failures.',flush=True)
    if a.validate_only: return
    if not jobs: raise ValueError('No successful summaries')
    keys=sorted(jobs)
    if a.limit is not None: keys=keys[:a.limit]
    out=Path(a.output_dir) if a.output_dir else run/('evaluation_v2' if a.limit is None else f'evaluation_v2_smoke_{a.limit}')
    out.mkdir(parents=True,exist_ok=True)
    scope=dict(schema='evaluation-v2.0',run_manifest_sha256=sha(run/'run_manifest.json'),limit=a.limit)
    scope_path=out/'scope.json'
    if scope_path.exists() and read(scope_path)!=scope: raise ValueError('Output scope differs; choose a separate directory')
    if not scope_path.exists(): atomic_json(scope_path,scope)
    # Exclusive advisory lock: do not run two evaluators against one output directory.
    import fcntl
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        engines={}
        try:
            if not a.report_only:
                for m in dict.fromkeys(a.metrics): evaluate_metric(m,a,manifest,jobs,keys,out,engines)
        finally:
            report(out,manifest,expected,jobs,failed,keys,a.limit is not None)


if __name__=='__main__': main()
