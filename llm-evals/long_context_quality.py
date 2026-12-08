#!/usr/bin/env python3
"""RULER-inspired long-context retrieval/multi-hop evaluation against vLLM.
Not the official NVIDIA RULER benchmark.
"""
import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

MODEL = 'Qwen/Qwen3.8-27B-FP8'


def make_records(rng, n=22000):
    records = []
    for i in range(n):
        key = f'SVC-{i:05d}-{rng.randrange(10**8):08d}'
        val = f'cfg-{rng.randrange(16**10):010x}'
        records.append(f'[Registry {i}] Service {key} has deployment checksum {val}. It uses PostgreSQL, retries, leases, audit logs, and idempotent job processing.\n')
    return records


def make_case(task, length, depth, seed, tok):
    rng = random.Random(f'{task}:{length}:{depth}:{seed}')
    records = make_records(rng)
    # Transform bulk filler to the requested approximate token length.
    base_tokens = tok.encode(''.join(records), add_special_tokens=False, verbose=False)
    # Long enough for all specified lengths; fail visibly if not.
    if len(base_tokens) < length:
        raise RuntimeError(f'Only {len(base_tokens)} filler tokens available; need {length}')
    token_budget = length - 1400
    if task == 'multikey':
        target_key = f'TARGET-{rng.randrange(10**16):016d}'
        expected = f'cfg-{rng.randrange(16**10):010x}'
        needle = f'\n[Registry update] Service {target_key} has deployment checksum {expected}. This is the authoritative final entry for this service.\n'
        question = f'What is the deployment checksum for service {target_key}? Reply with only the checksum.'
        inserts = [(depth/100, needle)]
    else:
        alias = f'ALIAS-{rng.randrange(10**14):014d}'
        key = f'TARGET-{rng.randrange(10**16):016d}'
        expected = f'cfg-{rng.randrange(16**10):010x}'
        # Two facts separated widely in the context; query needs both.
        fact_a = f'\n[Identity register] The canonical service for {alias} is {key}.\n'
        fact_b = f'\n[Deployment register] The deployment checksum for canonical service {key} is {expected}.\n'
        if depth <= 50:
            inserts = [(0.10, fact_a), (0.90, fact_b)]
        else:
            inserts = [(0.10, fact_b), (0.90, fact_a)]
        question = f'What is the deployment checksum of the canonical service referenced by {alias}? Reply with only the checksum.'
    # Insert at tokenizer-token offsets. The filler itself is intentionally noisy.
    pieces=[]
    prev=0
    for fraction, needle in sorted(inserts):
        pos=int(token_budget*fraction)
        pieces.append(tok.decode(base_tokens[prev:pos], skip_special_tokens=True))
        pieces.append(needle)
        prev=pos
    pieces.append(tok.decode(base_tokens[prev:token_budget], skip_special_tokens=True))
    body=''.join(pieces)
    # Unique marker at the beginning to defeat prefix caching between runs.
    marker=hashlib.sha256(f'{task}/{length}/{depth}/{seed}'.encode()).hexdigest()
    prompt=f'Run marker: {marker}\nBelow is a large technical registry. Some entries are distractors. Use only the exact identity relationships and records relevant to the question. Do not guess.\n\n{body}\nQuestion: {question}'
    messages=[{'role':'user','content':prompt}]
    estimated=len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    return messages, expected, estimated, question


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--model', default=MODEL)
    p.add_argument('--lengths', nargs='+', type=int, default=[32000,128000,220000])
    p.add_argument('--depths', nargs='+', type=int, default=[10,50,90])
    p.add_argument('--tasks', nargs='+', choices=['multikey','multihop'], default=['multikey','multihop'])
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--max-model-len', type=int, default=240000)
    p.add_argument('--output', default='quality-results.jsonl')
    p.add_argument('--tokenizer', default=MODEL)
    args=p.parse_args()
    tok=AutoTokenizer.from_pretrained(args.tokenizer)
    output=Path(args.output)
    for task in args.tasks:
        for length in args.lengths:
            for depth in ([10,90] if task=='multihop' else args.depths):
                messages, expected, estimated, question=make_case(task,length,depth,args.seed,tok)
                if estimated+128>args.max_model_len:
                    print(f'SKIP {task} {length} {depth}: estimated input {estimated} +128 exceeds --max-model-len {args.max_model_len}', flush=True)
                    continue
                request={'model':args.model,'messages':messages,'max_tokens':96,'temperature':0,'stream':False}
                begin=time.perf_counter()
                try:
                    res=requests.post(args.url.rstrip('/')+'/chat/completions',json=request,timeout=(30,1800))
                    res.raise_for_status()
                    data=res.json()
                    answer=data['choices'][0]['message'].get('content') or ''
                    usage=data.get('usage',{})
                    # Exact bounded substring match, rather than fuzzy overlap.
                    correct=bool(re.search(r'(?<![a-zA-Z0-9])'+re.escape(expected)+r'(?![a-zA-Z0-9])',answer))
                    status='ok'
                    error=None
                except Exception as e:
                    answer='';usage={};correct=False;status='error';error=str(e)
                result={'task':task,'target_length':length,'depth':depth,'seed':args.seed,
                        'estimated_input_tokens':estimated,'server_input_tokens':usage.get('prompt_tokens'),
                        'expected':expected,'answer':answer[:400],'correct':correct,
                        'duration_seconds':round(time.perf_counter()-begin,2), 'status':status,'error':error}
                with output.open('a',encoding='utf-8') as f:
                    f.write(json.dumps(result,ensure_ascii=False)+'\n')
                print(f"{task:8} ctx={length:6} depth={depth:3} local={estimated:6} server={str(result['server_input_tokens']):>6} score={int(correct)} time={result['duration_seconds']}s {status}",flush=True)
    print(f'Results saved to {output}')

if __name__=='__main__':
    main()
