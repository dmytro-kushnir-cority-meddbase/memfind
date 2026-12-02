"""Null-distribution floor per model: the cosine exceeded by 0.5% (p99.5) of prompt x item pairs that are not labels.

  null_floor.py --exe memfind.exe --store S --prompts prompts.jsonl --model gemma2 --source memories|chats --n 256 --total N
Memories: every item comes back (-k above the store size); label pairs are excluded. Chats: the top 2000 per
prompt are enough to place p99.5 of all pairs (rank 0.005 * items per prompt on average); --total is the
number of chat items, so the percentile is over all pairs, not only the returned ones.
"""
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument('--exe'); ap.add_argument('--store'); ap.add_argument('--prompts'); ap.add_argument('--model')
ap.add_argument('--source'); ap.add_argument('--n', type=int, default=256); ap.add_argument('--total', type=int, default=0)
ap.add_argument('--parallel', type=int, default=2)
a = ap.parse_args()
prompts = [json.loads(l) for l in open(a.prompts, encoding='utf-8')][:a.n]


def one(p):
    words = p['prompt'].split()
    if words and words[0].startswith('-'):
        words[0] = ' ' + words[0]
    flag = '--memories' if a.source == 'memories' else '--chats'
    res = subprocess.run([a.exe, *words, flag, '--json', '-k', '2000', '--no-fts', '--offline', '--model', a.model,
                          '--store', a.store], capture_output=True, text=True, encoding='utf-8')
    labels = set(p.get('labels', []))
    scores = []
    for line in res.stdout.splitlines():
        if line.strip():
            h = json.loads(line)
            if a.source == 'memories' and os.path.basename(h['file']).lower() in labels:
                continue
            scores.append(h['score'])
    return scores


with ThreadPoolExecutor(a.parallel) as pool:
    per = list(pool.map(one, prompts))
pooled = sorted((s for xs in per for s in xs), reverse=True)
total = a.total * len(prompts) if a.total else len(pooled)
for pct in (99.0, 99.5, 99.66):
    i = int(total * (100 - pct) / 100)
    print(f'{a.model} {a.source} p{pct}: {pooled[min(i, len(pooled) - 1)]:.3f}  (pairs {total}, returned {len(pooled)})')
