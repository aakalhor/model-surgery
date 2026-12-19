from lab import *
L=Lab()
dev={d['id']:d for d in json.load(open('dev/dev.json',encoding='utf-8'))}
s=dev['646-82']['ipa_str']
for name,cfg in [('v0',{}),('nostress',{'stress':False}),('rr',{'tap':'ɹ'}),('long',{'vowels':{"æ": "æ", "e": "ɛ", "o": "ɔ", "ɒ": "ɑː", "i": "iː", "u": "uː"}})]:
    pm=use_edit(L,cfg=cfg)
    a,d,t=fa(L,pm,s,f'o_{name}.wav'); print(name,len(a)/24000,''.join(L.inv[x] for x in t))
