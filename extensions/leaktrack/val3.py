"""Validation counts at Willow d=3 from the logs of w3pass.sh and w3lab.sh -> val3.json"""
import json,ast,re
J={}
for q in 'q10_7 q2_7 q4_5 q4_9 q6_11 q6_3 q6_7 q8_5 q8_9'.split():
    for b in 'XZ':
        l=open(f'innov/val_l3f_{q}_{b}.log').read().strip().split('\n')[-1]; assert ' r 50 ' in l,(q,b); d=ast.literal_eval(re.search(r'sums so far (\{.*\})',l).group(1)); J[f'{q} {b}']=dict(libra=d['li'],harmony=d['ha'],without_labels=d[f'v4w3_{q}_{b}_1'],with_labels=d[f'l3f_{q}_{b}'])
J['sum']={k:sum(v[k] for v in J.values()) for k in ('libra','harmony','without_labels','with_labels')}; J['shots']=18*15000; json.dump(J,open('val3.json','w'),indent=1); print(J['sum'],J['shots'])
