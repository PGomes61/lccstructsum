#!/usr/bin/env python3
"""Audit BERTScore input truncation without computing embeddings or changing scores."""
import argparse
import csv
import hashlib
import inspect
import json
import statistics
from importlib.metadata import version
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(p, rows):
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def counts(tokenizer, sent_encode, text):
    # Use the installed BERTScore implementation for both encodings.
    # Temporarily raise its tokenizer limit only for counting, never inference.
    limit = tokenizer.model_max_length
    used = sent_encode(tokenizer, text)
    try:
        tokenizer.model_max_length = max(limit, len(text.encode('utf-8')) + 16)
        full = sent_encode(tokenizer, text)
    finally:
        tokenizer.model_max_length = limit
    special = tokenizer.num_special_tokens_to_add(pair=False)
    original, retained = len(full) - special, len(used) - special
    if not 0 <= retained <= original or len(used) > limit:
        raise ValueError('Unexpected tokenizer length')
    if retained == original and used != full:
        raise ValueError('Encoding mismatch without truncation')
    if retained < original:
        content = full[1:-1]
        expected = content[:retained] if tokenizer.truncation_side == 'right' else content[-retained:]
        if used[1:-1] != expected or used[0] != full[0] or used[-1] != full[-1]:
            raise ValueError('Unexpected RoBERTa truncation behavior')
    return dict(tokens_full=original, tokens_used=retained, tokens_dropped=original-retained,
                fraction_dropped=(original-retained)/original if original else 0.0,
                truncated=retained < original)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', default='results/piloto_v2')
    a = p.parse_args()
    run = Path(a.run_dir)
    manifest = read(run/'run_manifest.json')
    cfg = manifest['config']
    data = Path(cfg['data_dir'])
    for name, digest in manifest['data_sha256'].items():
        if sha(data/name) != digest:
            raise ValueError(f'Changed source: {name}')
    docs = {}
    for line in (data/'documents.jsonl').read_text(encoding='utf-8').splitlines():
        d = json.loads(line)
        key = d['dataset'], d['doc_id']
        if key in docs:
            raise ValueError(f'Duplicate document: {key}')
        docs[key] = d
    expected = {(ds, did, c) for ds, did in manifest['cohort'] for c in cfg['conditions']}
    old_path = run/'evaluation/per_document.csv'
    old_meta = read(run/'evaluation/evaluation_manifest.json')
    if not old_meta.get('bert_score'):
        raise ValueError('No previous BERTScore recorded')
    old = {}
    with old_path.open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            key = r['dataset'], int(r['doc_id']), r['condition']
            if key in old:
                raise ValueError(f'Duplicate evaluation: {key}')
            old[key] = float(r['bertscore_f1'])
    from bert_score.utils import get_tokenizer, sent_encode
    tokenizer = get_tokenizer('roberta-large', use_fast=False)
    if tokenizer.model_max_length != 512 or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError('Unexpected RoBERTa context/special tokens; inspect before continuing')
    rows, seen, valid = [], set(), set()
    for f in sorted((run/'jobs').glob('*/result.json')):
        r = read(f)
        key = r['dataset'], r['doc_id'], r['condition']
        if key not in expected or key in seen:
            raise ValueError(f'Unexpected or duplicate job: {key}')
        seen.add(key)
        if r['status'] != 'ok':
            continue
        valid.add(key)
        d = docs[key[:2]]
        ids = sorted(r['selected_ids'])
        if len(set(ids)) != len(ids) or any(i < 1 or i > len(d['sentences']) for i in ids):
            raise ValueError(f'Invalid selected IDs: {key}')
        if ' '.join(d['sentences'][i-1] for i in ids) != r['summary']:
            raise ValueError(f'Summary mismatch: {key}')
        row = dict(dataset=key[0], doc_id=key[1], condition=key[2], n_selected=len(ids), bertscore_f1=old[key])
        for label, text in [('summary', r['summary']), ('reference', d['reference'])]:
            row.update({label+'_'+k:v for k,v in counts(tokenizer,sent_encode,text).items()})
        rows.append(row)
        print(f'BERTScore token audit {len(rows)}/{len(old)}: {key}', flush=True)
    if not rows or valid != set(old):
        raise ValueError('Mismatch between valid jobs and previous evaluation')
    complete = {k[:2] for k in valid if all((*k[:2],c) in valid for c in cfg['conditions'])}
    aggregates = []
    for cohort, subset in [('available',rows),('complete',[r for r in rows if (r['dataset'],r['doc_id']) in complete])]:
        for ds,c in sorted({(r['dataset'],r['condition']) for r in subset}):
            group = [r for r in subset if (r['dataset'],r['condition'])==(ds,c)]
            ag = dict(cohort=cohort,dataset=ds,condition=c,n=len(group),bertscore_f1_mean=statistics.mean(r['bertscore_f1'] for r in group))
            for label in ['summary','reference']:
                ag[label+'_n_truncated'] = sum(r[label+'_truncated'] for r in group)
                ag[label+'_fraction_truncated'] = ag[label+'_n_truncated']/len(group)
                for field in ['tokens_full','tokens_used','tokens_dropped','fraction_dropped']:
                    ag[label+'_'+field+'_mean'] = statistics.mean(r[label+'_'+field] for r in group)
                ag[label+'_tokens_full_max'] = max(r[label+'_tokens_full'] for r in group)
            aggregates.append(ag)
    out = run/'audit_bertscore'
    out.mkdir(exist_ok=True)
    write_csv(out/'per_document.csv',rows)
    write_csv(out/'aggregate.csv',aggregates)
    meta = dict(bert_score_package=version('bert-score'),transformers=version('transformers'),tokenizer_class=type(tokenizer).__name__,model='roberta-large',use_fast=False,model_max_length=tokenizer.model_max_length,special_tokens=2,truncation_side=tokenizer.truncation_side,previous_bert_score_hash=old_meta['bert_score'],previous_evaluation_sha256=sha(old_path),sent_encode_source=inspect.getsource(sent_encode),valid_jobs=len(valid),expected_jobs=len(expected),missing_or_failed=sorted(expected-valid),complete_documents=len(complete),summary_truncated=sum(r['summary_truncated'] for r in rows),reference_truncated_pairs=sum(r['reference_truncated'] for r in rows),reference_truncated_unique_documents=len({(r['dataset'],r['doc_id']) for r in rows if r['reference_truncated']}),scores_recalculated=False,token_counts_exclude_special_tokens=True)
    (out/'audit_manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(meta,indent=2,ensure_ascii=False),flush=True)
    print('Output:',out,flush=True)


if __name__ == '__main__':
    main()
