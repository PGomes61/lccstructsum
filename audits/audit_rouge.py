#!/usr/bin/env python3
"""Read-only audit of existing inference outputs; writes a separate audit directory."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from importlib.metadata import version

from rouge_score import rouge_scorer
from nltk.tokenize import sent_tokenize


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', default='results/piloto_v2')
    a = p.parse_args()
    run = Path(a.run_dir)
    manifest = read(run / 'run_manifest.json')
    cfg = manifest['config']
    data = Path(cfg['data_dir'])
    for name, digest in manifest['data_sha256'].items():
        if sha(data / name) != digest:
            raise ValueError(f'Changed source: {name}')
    docs = {}
    for line in (data / 'documents.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            d = json.loads(line)
            key = (d['dataset'], d['doc_id'])
            if key in docs:
                raise ValueError(f'Duplicate document: {key}')
            docs[key] = d
    expected = {(ds, doc, c) for ds, doc in manifest['cohort'] for c in cfg['conditions']}
    previous_path = run / 'evaluation' / 'per_document.csv'
    with previous_path.open(encoding='utf-8', newline='') as f:
        previous = {}
        for r in csv.DictReader(f):
            key = (r['dataset'], int(r['doc_id']), r['condition'])
            if key in previous:
                raise ValueError(f'Duplicate evaluation: {key}')
            previous[key] = r
    # Same two metrics as evaluator.py; two explicit Lsum segmentation protocols.
    scorer = rouge_scorer.RougeScorer(['rouge2', 'rougeL', 'rougeLsum'], use_stemmer=True)
    def lines(text):
        return '\n'.join(sent_tokenize(text, language='english'))
    rows, seen, valid = [], set(), set()
    for f in sorted((run / 'jobs').glob('*/result.json')):
        r = read(f)
        key = (r['dataset'], r['doc_id'], r['condition'])
        if key not in expected or key in seen:
            raise ValueError(f'Unexpected or duplicate job: {key}')
        seen.add(key)
        if r['status'] != 'ok':
            continue
        valid.add(key)
        d = docs[key[:2]]
        ids = sorted(r['selected_ids'])
        if len(set(ids)) != len(ids) or any(i < 1 or i > len(d['sentences']) for i in ids):
            raise ValueError(f'Invalid IDs: {key}')
        nodes = [d['sentences'][i-1] for i in ids]
        if ' '.join(nodes) != r['summary']:
            raise ValueError(f'Summary mismatch: {key}')
        ref, pred = d['reference'], r['summary']
        base = scorer.score(ref, pred)
        ref_lines = lines(ref)
        text_lsum = scorer.score(ref_lines, lines(pred))['rougeLsum'].fmeasure
        node_lsum = scorer.score(ref_lines, '\n'.join(n.replace('\n', ' ') for n in nodes))['rougeLsum'].fmeasure
        old = previous[key]
        r2, rl = base['rouge2'].fmeasure, base['rougeL'].fmeasure
        row = dict(dataset=key[0], doc_id=key[1], condition=key[2], n_selected=len(ids),
                   rouge2=r2, rougeL=rl, rougeLsum_punkt=text_lsum, rougeLsum_nodes=node_lsum,
                   delta_punkt_vs_L=text_lsum-rl, delta_nodes_vs_L=node_lsum-rl,
                   rouge2_reproduced=math.isclose(r2,float(old['rouge2']),abs_tol=1e-10,rel_tol=0),
                   rougeL_reproduced=math.isclose(rl,float(old['rougeL']),abs_tol=1e-10,rel_tol=0),
                   bertscore_f1=old.get('bertscore_f1',''))
        rows.append(row)
        print(f'ROUGE audit {len(rows)}/{len(previous)}: {key}', flush=True)
    if valid != set(previous) or not rows:
        raise ValueError('Mismatch between valid jobs and existing evaluation')
    metrics = ['rouge2','rougeL','rougeLsum_punkt','rougeLsum_nodes','delta_punkt_vs_L','delta_nodes_vs_L']
    complete = {k for k in docs if all((*k,c) in valid for c in cfg['conditions'])}
    aggregate = []
    for cohort, subset in [('available',rows),('complete',[r for r in rows if (r['dataset'],r['doc_id']) in complete])]:
        for ds,c in sorted({(r['dataset'],r['condition']) for r in subset}):
            group = [r for r in subset if (r['dataset'],r['condition'])==(ds,c)]
            aggregate.append(dict(cohort=cohort,dataset=ds,condition=c,n=len(group),**{m+'_mean':statistics.mean(r[m] for r in group) for m in metrics}))
    out = run / 'audit_rouge'
    out.mkdir(exist_ok=True)
    write_csv(out / 'per_document.csv',rows)
    write_csv(out / 'aggregate.csv',aggregate)
    meta = dict(rouge_score_version=version('rouge-score'),nltk_version=version('nltk'),stemming=True,scale='0–1',valid_jobs=len(valid),expected_jobs=len(expected),missing_or_failed=sorted(expected-valid),complete_documents=len(complete),previous_evaluation_sha256=sha(previous_path),rouge2_reproduced=sum(r['rouge2_reproduced'] for r in rows),rougeL_reproduced=sum(r['rougeL_reproduced'] for r in rows),protocols={'rougeL':'whole text (original evaluator)','rougeLsum_punkt':'English NLTK Punkt on both texts','rougeLsum_nodes':'English NLTK Punkt reference; original selected nodes as candidate segments'},bertscore='copied from existing evaluation; not recalculated')
    (out/'audit_manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(meta,indent=2,ensure_ascii=False),flush=True)
    print(f'Output: {out}',flush=True)
    if meta['rouge2_reproduced'] != len(rows) or meta['rougeL_reproduced'] != len(rows):
        raise SystemExit('WARNING: baseline ROUGE mismatch; inspect audit before interpretation')

if __name__ == '__main__':
    main()
