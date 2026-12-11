#!/usr/bin/env python3
"""Compare v2 against the completed pilot audits; no neural inference required."""
import argparse,csv,json,math
from pathlib import Path

def read(p):
    out={}
    with p.open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            k=(r['dataset'],int(r['doc_id']),r['condition'])
            if k in out: raise ValueError(f'Duplicate row: {p} {k}')
            out[k]=r
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',default='results/piloto_v2'); p.add_argument('--output-dir')
    p.add_argument('--metrics',nargs='+',choices=['rouge','bertscore','bertscore_full'],default=['rouge','bertscore','bertscore_full'])
    a=p.parse_args(); run=Path(a.run_dir); out=Path(a.output_dir) if a.output_dir else run/'evaluation_v2'
    new=read(out/'per_document.csv'); stats={}; failures=[]
    for metric in dict.fromkeys(a.metrics):
        if metric=='rouge':
            old=read(run/'audit_rouge/per_document.csv'); mapping={m+'_f1':m for m in ('rouge2','rougeL','rougeLsum_punkt','rougeLsum_nodes')}; tol=1e-10
        else:
            old=read(run/'compare_bertscore_full/per_document.csv'); prefix='standard' if metric=='bertscore' else 'full'
            mapping={metric+'_'+s:prefix+'_'+s for s in ('precision','recall','f1')}; tol=1e-5
        if set(new)!=set(old) or len(old)!=99: raise ValueError(f'{metric}: expected the same 99 pilot pairs')
        errs=[]; diag_errors=0
        for k,r in old.items():
            for field,prev in mapping.items():
                try: e=abs(float(new[k][field])-float(r[prev]))
                except (KeyError,ValueError): e=math.inf
                if not math.isfinite(e) or e>tol: failures.append([metric,list(k),field,e if math.isfinite(e) else None])
                errs.append(e)
            if metric!='rouge':
                for label in ('summary','reference'):
                    if int(new[k][label+'_tokens_full'])!=int(r[label+'_tokens']) or int(new[k][label+'_segments'])!=int(r[label+'_segments']):
                        diag_errors+=1; failures.append([metric,list(k),label+'_diagnostics',None])
        stats[metric]={'n':len(old),'comparisons':len(errs),'tolerance':tol,'max_error':max(errs) if all(math.isfinite(x) for x in errs) else None,'failed_comparisons':sum(not math.isfinite(x) or x>tol for x in errs),'diagnostic_failures':diag_errors}
    result={'passed':not failures,'metrics':stats,'failures':failures}
    (out/'regression_validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False)); return int(bool(failures))

if __name__=='__main__': raise SystemExit(main())
