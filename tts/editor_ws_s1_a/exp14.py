from lab import *
import sys
L=Lab()
dev={d['id']:d for d in json.load(open('dev/dev.json',encoding='utf-8'))}
pm=use_edit(L)
for k in sys.argv[1:]:
    a,d,t=fa(L,pm,dev[k]['ipa_str'],f'o_{k}.wav'); print(k,round(len(a)/24000,2),''.join(L.inv[x] for x in t)); print(dev[k]['text'])
