"""Ten-query evaluation of a memfind document search.

before mode: the workaround index (Codex-memory passages under a junction), `--memories --json`.
after mode:  the new documents source, `--docs <name> --json` with path/lineFrom/lineTo/text.

Prints, per query, the rank of the first correct hit and the number of correct hits in the
top 3 and top 10, then the totals. Writes every hit to --out for inspection.
"""
import argparse, bisect, json, re, subprocess, sys, time
from collections import defaultdict


def rel(path):
    p = path.replace('\\', '/')
    for marker in ('/rollout_summaries/', '/official/md/'):
        i = p.lower().find(marker)
        if i >= 0:
            return p[i + len(marker):]
    return p


def correct(hit, gold):
    file, a, b, text = hit['file'], hit['from'], hit['to'], hit.get('text', '')
    for g in gold:
        if 'dir' in g:
            if file.lower().startswith(g['dir']) and re.search(g['regex'], text, re.I):
                return True
            continue
        if file.lower() != g['file'].lower():
            continue
        if 'contains' in g:
            if g['contains'].lower() in text.lower():
                return True
            continue
        if a <= g['to'] and b >= g['from']:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', required=True)
    ap.add_argument('--gold', required=True)
    ap.add_argument('--mode', choices=['before', 'after'], required=True)
    ap.add_argument('--index', help='before mode: index.json, to derive passage end lines')
    ap.add_argument('--out', required=True)
    ap.add_argument('-k', type=int, default=10)
    ap.add_argument('extra', nargs=argparse.REMAINDER, help='memfind arguments after --')
    a = ap.parse_args()
    extra = [x for x in a.extra if x != '--']

    starts = defaultdict(list)
    if a.mode == 'before':
        with open(a.index, encoding='utf-8') as f:
            for item in json.load(f)['items']:
                starts[rel(item['file']).lower()].append(item.get('line', 0))
        for v in starts.values():
            v.sort()

    gold = json.load(open(a.gold, encoding='utf-8'))
    totals = {'top1': 0, 'top3': 0, 'top10': 0, 'found': 0, 'mrr': 0.0}
    rows = []
    with open(a.out, 'w', encoding='utf-8') as out:
        for q in gold:
            cmd = [a.exe, *q['query'].split(), '-k', str(a.k), '--json', '--offline', *extra]
            t = time.perf_counter()
            res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
            ms = (time.perf_counter() - t) * 1000
            hits = []
            for line in res.stdout.splitlines():
                if not line.strip():
                    continue
                h = json.loads(line)
                if a.mode == 'before':
                    f = rel(h['file'])
                    s = starts.get(f.lower(), [])
                    i = bisect.bisect_right(s, h['line'])
                    end = s[i] - 1 if i < len(s) else 10**9
                    hits.append({'file': f, 'from': h['line'], 'to': end, 'text': h.get('description', '')})
                else:
                    hits.append({'file': rel(h['file']), 'from': h['lineFrom'], 'to': h['lineTo'],
                                 'text': h.get('text', ''), 'heading': h.get('heading', ''),
                                 'models': h.get('models')})
            first = None
            flags = []
            for r, h in enumerate(hits, 1):
                ok = correct(h, q['gold'])
                second = (not ok) and 'second' in q and correct(h, q['second'])
                h.update(rank=r, correct=ok, second=second)
                flags.append('Y' if ok else ('s' if second else '.'))
                if ok and first is None:
                    first = r
                out.write(json.dumps({'qid': q['id'], **h}, ensure_ascii=False) + '\n')
            top3 = sum(h['correct'] for h in hits[:3])
            top10 = sum(h['correct'] for h in hits[:10])
            totals['top1'] += first == 1
            totals['top3'] += top3 > 0
            totals['top10'] += top10 > 0
            totals['found'] += first is not None
            totals['mrr'] += 1 / first if first else 0
            rows.append((q['id'], first, top3, top10, ''.join(flags), ms, res.returncode))
            print(f"q{q['id']:>2}  first={first if first else '-':>2}  top3={top3}  top10={top10}  "
                  f"{''.join(flags):<10}  {ms:6.0f} ms  exit={res.returncode}  {q['query']}")
            if res.returncode != 0 and res.stderr:
                print('    stderr:', res.stderr.strip()[:300])
    n = len(gold)
    print(f"queries {n}: first hit at rank 1 in {totals['top1']}, in top 3 in {totals['top3']}, "
          f"in top 10 in {totals['top10']}; MRR@10 {totals['mrr'] / n:.3f}")


if __name__ == '__main__':
    main()
