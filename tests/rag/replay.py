"""Memory ranking replay on the labelled prompts of tests/RankingReplay/artifacts/coverage.jsonl.

The prompts file of the 2026-10-23 tuning is gone; coverage.jsonl keeps each labelled prompt's id
(<session>:<line>) and its labels (memory notes Read in that turn). The prompt text is read back from the
Claude transcript. Every prompt is searched against ONE current memory snapshot (not the store as it stood
at the time), so absolute numbers differ from the tuning run; use it for A/B between rankings only.

  replay.py extract --coverage ... --projects ~/.claude/projects --out prompts.jsonl
  replay.py run --prompts prompts.jsonl --exe memfind.exe --name X --out results.jsonl -- <memfind args>
  replay.py score results*.jsonl
"""
import argparse, json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def text_of(record):
    msg = record.get('message') or {}
    content = msg.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(b.get('text', '') for b in content if isinstance(b, dict) and b.get('type') == 'text')
    return ''


def extract(a):
    index = {}
    for p in Path(a.projects).rglob('*.jsonl'):
        index.setdefault(p.stem.lower(), p)
    n = missing = 0
    with open(a.out, 'w', encoding='utf-8') as out:
        for line in open(a.coverage, encoding='utf-8'):
            row = json.loads(line)
            labels = sorted(row['label_statuses'].keys())
            if not labels:
                continue
            session, number = row['id'].rsplit(':', 1)
            path = index.get(session.lower())
            prompt = None
            if path:
                with open(path, encoding='utf-8', errors='replace') as f:
                    for i, l in enumerate(f, 1):
                        if i == int(number):
                            try:
                                prompt = text_of(json.loads(l))
                            except ValueError:
                                pass
                            break
            if not prompt or not prompt.strip():
                missing += 1
                continue
            n += 1
            out.write(json.dumps({'id': row['id'], 'ts': row['ts'], 'before_hook': row['before_hook'],
                                  'labels': labels, 'prompt': prompt[:2000]}, ensure_ascii=False) + '\n')
    print(f'{n} prompts written, {missing} not recoverable')


def run(a):
    prompts = [json.loads(l) for l in open(a.prompts, encoding='utf-8')]
    extra = [x for x in a.extra if x != '--']

    def one(p):
        words = p['prompt'].split()
        if words and words[0].startswith('-'):
            words[0] = ' ' + words[0]
        cmd = [a.exe, *words, '--memories', '--json', '-k', '10', '--offline', *extra]
        t = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
        ms = (time.perf_counter() - t) * 1000
        files = []
        for line in res.stdout.splitlines():
            if line.strip():
                files.append(os.path.basename(json.loads(line)['file']).lower())
        return {'id': p['id'], 'name': a.name, 'before_hook': p['before_hook'], 'labels': p['labels'],
                'ranked': files, 'ms': ms, 'exit': res.returncode}

    with ThreadPoolExecutor(a.parallel) as pool, open(a.out, 'w', encoding='utf-8') as out:
        for r in pool.map(one, prompts):
            out.write(json.dumps(r) + '\n')
    print('done', a.name)


def metrics(r):
    labels = set(r['labels'])
    ranked = r['ranked'][:10]
    dcg = sum(1 / math.log2(i + 2) for i, f in enumerate(ranked) if f in labels)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(labels), 10)))
    rr = next((1 / (i + 1) for i, f in enumerate(ranked) if f in labels), 0)
    return {'ndcg10': dcg / ideal if ideal else 0, 'recall10': len(labels & set(ranked)) / len(labels),
            'hit3': float(any(f in labels for f in ranked[:3])), 'mrr10': rr}


def score(a):
    by = {}
    for path in a.results:
        for l in open(path, encoding='utf-8'):
            r = json.loads(l)
            by.setdefault(r['name'], {})[r['id']] = r
    names = list(by)
    common = set.intersection(*(set(v) for v in by.values()))
    base = names[0]
    print(f'{len(common)} prompts in every run; paired deltas against {base} (95% bootstrap CI)')
    import random
    for subset in ('all', 'before_hook'):
        ids = sorted(i for i in common if subset == 'all' or by[base][i]['before_hook'])
        print(f'\n[{subset}] n={len(ids)}')
        print(f"{'run':28} {'nDCG@10':>8} {'R@10':>6} {'hit@3':>6} {'MRR':>6}   dNDCG [CI]")
        basem = {i: metrics(by[base][i]) for i in ids}
        for name in names:
            m = {i: metrics(by[name][i]) for i in ids}
            avg = {k: sum(x[k] for x in m.values()) / len(ids) for k in ('ndcg10', 'recall10', 'hit3', 'mrr10')}
            d = [m[i]['ndcg10'] - basem[i]['ndcg10'] for i in ids]
            rnd = random.Random(7)
            boots = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(2000))
            ms = sorted(by[name][i]['ms'] for i in ids)
            print(f"{name:28} {avg['ndcg10']:8.3f} {avg['recall10']:6.3f} {avg['hit3']:6.3f} {avg['mrr10']:6.3f}"
                  f"   {sum(d) / len(d):+.3f} [{boots[50]:+.3f}, {boots[1949]:+.3f}]  p50 {ms[len(ms) // 2]:.0f} ms")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract'); e.add_argument('--coverage'); e.add_argument('--projects'); e.add_argument('--out')
    r = sub.add_parser('run'); r.add_argument('--prompts'); r.add_argument('--exe'); r.add_argument('--name')
    r.add_argument('--out'); r.add_argument('--parallel', type=int, default=4); r.add_argument('extra', nargs=argparse.REMAINDER)
    s = sub.add_parser('score'); s.add_argument('results', nargs='+')
    a = ap.parse_args()
    {'extract': extract, 'run': run, 'score': score}[a.cmd](a)
