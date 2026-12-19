import json,sys
sys.stdout.reconfigure(encoding='utf-8')
v=json.load(open('weights/vocab.json',encoding='utf-8'))
rows=json.load(open('row_audit.json',encoding='utf-8'))
print(len(rows), len(v), max(v.values()))
print('USED', ' '.join(f"{r['symbol']}:{r['index']}:{r['english_count']}" for r in rows if r['english_count']>0))
print('UNUSED')
for r in rows:
    if r['english_count']==0: print(f"  {r['symbol']!r}:{r['index']} nb={r['norm_plbert']:.2f} nt={r['norm_textenc']:.1f} near={r['nearest_used_symbol']!r} cos={r['cos_nearest']:.2f} untr={r['untrained']} invocab={r['symbol'] in v}")
