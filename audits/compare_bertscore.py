#!/usr/bin/env python3
"""Paired pilot experiment: conventional vs experimental full-coverage BERTScore."""
import argparse, csv, hashlib, json, math, statistics, time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic_json(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    tmp.replace(p)


def write_csv(p, rows):
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(p)


def chunks(ids, size=510):
    return [ids[i:i+size] for i in range(0,len(ids),size)] or [[]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', default='results/piloto_v2')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--limit', type=int, default=None, help='Smoke test; separate output directory')
    ap.add_argument('--tolerance', type=float, default=1e-5)
    a = ap.parse_args()
    if a.limit is not None and a.limit < 1: ap.error('--limit must be positive')
    if a.threads < 1 or a.tolerance <= 0: ap.error('Invalid threads/tolerance')
    run = Path(a.run_dir)
    audit = run/'audit_bertscore'
    am = read(audit/'audit_manifest.json')
    manifest = read(run/'run_manifest.json')
    data = Path(manifest['config']['data_dir'])
    for name, digest in manifest['data_sha256'].items():
        if sha(data/name) != digest: raise ValueError(f'Changed source: {name}')
    old = run/'evaluation/per_document.csv'
    if sha(old) != am['previous_evaluation_sha256']: raise ValueError('Previous evaluation changed')
    docs = {(d['dataset'],d['doc_id']):d for d in map(json.loads,(data/'documents.jsonl').read_text().splitlines())}
    key = lambda r: (r['dataset'],int(r['doc_id']),r['condition'])
    with (audit/'per_document.csv').open(newline='') as f:
        ar = {key(r):r for r in csv.DictReader(f)}
    jobs = {}
    for p in sorted((run/'jobs').glob('*/result.json')):
        r=read(p)
        if r['status']=='ok':
            k=key(r)
            if k in jobs: raise ValueError(f'Duplicate job {k}')
            d=docs[k[:2]]; ids=sorted(r['selected_ids'])
            if len(set(ids))!=len(ids) or any(i<1 or i>len(d['sentences']) for i in ids): raise ValueError(f'Invalid IDs {k}')
            if ' '.join(d['sentences'][i-1] for i in ids)!=r['summary']: raise ValueError(f'Summary mismatch {k}')
            jobs[k]=(r['summary'],d['reference'],sha(p))
    if set(jobs)!=set(ar) or len(jobs)!=am['valid_jobs']: raise ValueError('Audit/job mismatch')
    # Smoke test includes both a truncated and a non-truncated example first.
    keys=sorted(jobs)
    if a.limit is not None:
        long=[k for k in keys if ar[k]['summary_truncated']=='True' or ar[k]['reference_truncated']=='True']
        short=[k for k in keys if k not in long]
        first=short[:1]+long[:1]
        keys=(first+[k for k in keys if k not in first])[:a.limit]
    import torch
    from bert_score.utils import get_model, get_tokenizer, sent_encode, bert_cos_score_idf, greedy_cos_idf
    torch.set_num_threads(a.threads)
    if version('bert-score')!=am['bert_score_package'] or version('transformers')!=am['transformers']:
        raise ValueError('Library versions differ from token audit')
    tok=get_tokenizer('roberta-large',use_fast=False)
    if tok.model_max_length!=512 or tok.num_special_tokens_to_add(pair=False)!=2 or tok.truncation_side!='right': raise ValueError('Unexpected tokenizer configuration')
    out=run/('compare_bertscore_full' if a.limit is None else f'compare_bertscore_smoke_{a.limit}')
    out.mkdir(exist_ok=True)
    meta=dict(protocol='full-coverage-v1', model='roberta-large',layer=17,idf=False,rescale=False,use_fast=False,chunk_size=510,overlap=0,special_policy='keep only first BOS and last EOS, zero weight, eligible for alignment',device=a.device,threads=a.threads,tolerance=a.tolerance,versions={n:version(n) for n in ['bert-score','transformers','torch']},previous_hash=am['previous_bert_score_hash'],audit_sha256=sha(audit/'per_document.csv'),audit_manifest_sha256=sha(audit/'audit_manifest.json'),run_manifest_sha256=sha(run/'run_manifest.json'),script_sha256=sha(Path(__file__)),jobs=[list(k)+[jobs[k][2]] for k in keys])
    mp=out/'protocol.json'
    if mp.exists() and read(mp)!=meta: raise ValueError('Protocol changed; move old output directory before rerunning')
    atomic_json(mp,meta)
    model=None
    weights=defaultdict(lambda:1.0,{tok.cls_token_id:0.,tok.sep_token_id:0.})
    def full_ids(text):
        limit=tok.model_max_length
        try:
            tok.model_max_length=max(limit,len(text.encode('utf-8'))+16)
            ids=sent_encode(tok,text)
        finally: tok.model_max_length=limit
        if ids[0]!=tok.cls_token_id or ids[-1]!=tok.sep_token_id or len(ids)<3: raise ValueError('Unexpected or empty token sequence')
        if sent_encode(tok,text)!=[ids[0]]+ids[1:-1][:510]+[ids[-1]]: raise ValueError('Prefix mismatch')
        return ids
    def embed(ids):
        parts=chunks(ids[1:-1]); vecs=[]
        for i, part in enumerate(parts):
            x=torch.tensor([[ids[0],*part,ids[-1]]],device=a.device)
            with torch.inference_mode():
                h=model(input_ids=x,attention_mask=torch.ones_like(x))[0][0].cpu()
            vecs.append(h[0 if i==0 else 1:len(h) if i==len(parts)-1 else -1])
        return torch.cat(vecs).clone(),len(parts)
    def full_score(c,r):
        ce,nc=embed(c); re,nr=embed(r)
        def args(e,ids):
            return e.unsqueeze(0),torch.ones((1,len(ids))),torch.tensor([[weights[i] for i in ids]],dtype=torch.float32)
        if len(ce)!=len(c) or len(re)!=len(r): raise ValueError('Coverage mismatch')
        p,rr,f=greedy_cos_idf(*args(re,r),*args(ce,c))
        return [float(t.item()) for t in (p,rr,f)],nc,nr
    rows=[]; cache=out/'pairs'; cache.mkdir(exist_ok=True)
    for i,k in enumerate(keys,1):
        f=cache/f'{k[0]}_{k[1]}_{k[2]}.json'
        if f.exists(): row=read(f)
        else:
            if model is None:
                print('Loading RoBERTa-large, layer 17...',flush=True)
                model=get_model('roberta-large',17,False).to(a.device).eval()
            start=time.monotonic(); c,r,_=jobs[k]; aa=ar[k]
            ci,ri=full_ids(c),full_ids(r)
            if len(ci)-2!=int(aa['summary_tokens_full']) or len(ri)-2!=int(aa['reference_tokens_full']): raise ValueError(f'Token audit mismatch {k}')
            conventional=bert_cos_score_idf(model,[r],[c],tok,weights,device=a.device,batch_size=1,all_layers=False).cpu()[0].tolist()
            full,nc,nr=full_score(ci,ri)
            prior=float(aa['bertscore_f1']); delta=full[2]-conventional[2]; err=conventional[2]-prior
            if not all(math.isfinite(v) for v in conventional+full): raise ValueError(f'Nonfinite score {k}')
            row=dict(dataset=k[0],doc_id=k[1],condition=k[2],summary_tokens=len(ci)-2,reference_tokens=len(ri)-2,summary_segments=nc,reference_segments=nr,truncated=nc>1 or nr>1,prior_f1=prior,standard_precision=conventional[0],standard_recall=conventional[1],standard_f1=conventional[2],full_precision=full[0],full_recall=full[1],full_f1=full[2],delta_f1=delta,delta_points=100*delta,standard_minus_prior=err,prior_pass=abs(err)<=a.tolerance,control_pass=(abs(delta)<=a.tolerance and all(abs(x-y)<=a.tolerance for x,y in zip(full,conventional))) if nc==nr==1 else None,seconds=time.monotonic()-start)
            atomic_json(f,row)
        rows.append(row)
        print(f'[{i}/{len(keys)}] {k} standard={row["standard_f1"]:.6f} full={row["full_f1"]:.6f} delta={row["delta_points"]:+.4f} pp',flush=True)
        write_csv(out/'per_document.csv',rows)
    cfg=manifest['config']; valid=set(keys)
    complete={k[:2] for k in keys if all((*k[:2],c) in valid for c in cfg['conditions'])}
    ag=[]
    for cohort, subset in [('available',rows),('complete',[r for r in rows if (r['dataset'],r['doc_id']) in complete])]:
        for ds,c in sorted({(r['dataset'],r['condition']) for r in subset}):
            g=[r for r in subset if (r['dataset'],r['condition'])==(ds,c)]
            ag.append(dict(cohort=cohort,dataset=ds,condition=c,n=len(g),n_truncated=sum(r['truncated'] for r in g),standard_mean=statistics.mean(r['standard_f1'] for r in g),full_mean=statistics.mean(r['full_f1'] for r in g),mean_delta_points=statistics.mean(r['delta_points'] for r in g)))
    write_csv(out/'aggregate.csv',ag)
    controls=[r for r in rows if not r['truncated']]; affected=[r for r in rows if r['truncated']]
    result=dict(n=len(rows),controls=len(controls),affected=len(affected),prior_failures=sum(not r['prior_pass'] for r in rows),control_failures=sum(not r['control_pass'] for r in controls),max_prior_error=max(abs(r['standard_minus_prior']) for r in rows),max_control_error=max((abs(r['delta_f1']) for r in controls),default=None),affected_mean_delta_points=statistics.mean(r['delta_points'] for r in affected) if affected else None,complete_documents=len(complete),smoke=a.limit is not None)
    atomic_json(out/'validation.json',result); print(json.dumps(result,indent=2),flush=True)
    if result['prior_failures'] or result['control_failures']: raise SystemExit('Validation failed; inspect before interpreting differences')

if __name__=='__main__': main()
