import json,statistics as s,glob,os,sys
from itertools import combinations
R={}
for d in sorted(glob.glob('corse/*')):
    n=os.path.basename(d); o=[n]
    try: c=json.load(open(d+'/chat.json',encoding='utf-8'))['chat']
    except Exception: print(n,'senza chat'); continue
    R[n]=c
    big=[r['ttft'] for r in c if 1000<=r['nuovi']<3000]; sm=[r['ttft'] for r in c if r['nuovi']<1000]
    o.append('chat: scrive %.1f  ttft>=1000 %.2f (%d)  ttft<1000 %.2f  turno0 %.2f'%(s.median(r['dec'] for r in c if r['dec']),s.mean(big),len(big),s.mean(sm) if sm else 0,c[0]['ttft']))
    try:
        t=open(d+'/benchmark.txt',encoding='utf-8').read(); j=json.loads([l for l in t.splitlines() if l.startswith('summary ')][-1][8:])
        for k,x in j.items(): o.append('%s legge %.0f scrive %.1f (%.0f-%.0f)'%(k,x['prefill_tok_s']['median'],x['decode_tok_s']['median'],x['decode_tok_s']['min'],x['decode_tok_s']['max']))
    except Exception as e: o.append('no bench')
    print(' | '.join(o))
for a,b in combinations(R,2):
    print(a,b,'testi uguali',sum(x['testo']==y['testo'] for x,y in zip(R[a],R[b])),'/10')
