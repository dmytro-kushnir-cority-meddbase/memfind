"""BM25-only ranks of the ten queries under several FTS5 tokenizers, on the passages of a memfind.db."""
import json, re, sqlite3, sys, time
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
from docs_eval import correct

STOP = set("""a an and are as at be by can do does for from how i if in into is it its me my of on or so that the their
them then there these this to was we what when where which who why will with you your our us should would could has
have had been being were not no any all about after before than too very just""".split())


def match(query, trigram=False):
    terms = []
    for word in query.split():
        parts = [p.lower() for p in re.split(r'[^0-9A-Za-z]+', word) if p]
        if not parts or (len(parts) == 1 and parts[0] in STOP):
            continue
        if trigram and any(len(p) < 3 for p in parts):
            continue
        t = '"' + ' '.join(parts) + '"'
        if t not in terms:
            terms.append(t)
    return ' OR '.join(terms)


db, gold = sys.argv[1], json.load(open(sys.argv[2], encoding='utf-8'))
src = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
rows = src.execute("""SELECT p.id, f.title || CASE WHEN p.heading = '' THEN '' ELSE ' > ' || p.heading END, p.text,
                      f.path, p.line_from, p.line_to FROM doc_passages p JOIN doc_files f ON f.id = p.file_id""").fetchall()
meta = {r[0]: r for r in rows}
for name, tok in [('unicode61', 'unicode61 remove_diacritics 2'), ('porter', 'porter unicode61 remove_diacritics 2'),
                  ('trigram', 'trigram')]:
    m = sqlite3.connect(':memory:')
    m.execute(f"CREATE VIRTUAL TABLE t USING fts5(heading, text, tokenize='{tok}')")
    m.executemany('INSERT INTO t(rowid, heading, text) VALUES(?,?,?)', [(r[0], r[1], r[2]) for r in rows])
    m.commit()
    size = sum(len(x[0] or b'') for x in m.execute('SELECT block FROM t_data'))
    firsts = []
    t0 = time.perf_counter()
    for q in gold:
        expr = match(q['query'], name == 'trigram')
        ids = [r[0] for r in m.execute('SELECT rowid FROM t WHERE t MATCH ? ORDER BY bm25(t, 2.0, 1.0) LIMIT 30', (expr,))] if expr else []
        first = next((i + 1 for i, pid in enumerate(ids)
                      if correct({'file': meta[pid][3], 'from': meta[pid][4], 'to': meta[pid][5], 'text': meta[pid][2]}, q['gold'])), None)
        firsts.append(first)
    ms = (time.perf_counter() - t0) * 1000 / len(gold)
    top3 = sum(1 for f in firsts if f and f <= 3)
    top10 = sum(1 for f in firsts if f and f <= 10)
    print(f"{name:10} index {size / 1e6:5.1f} MB  first-correct ranks {firsts}  top3 {top3}  top10 {top10}  {ms:.1f} ms/query")
