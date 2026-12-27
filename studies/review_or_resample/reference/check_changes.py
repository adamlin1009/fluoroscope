"""Frozen-advice diagnostic. Use locally only after ALL predictions are sealed.
One JSON object per table variant. Fields: id (matches tasks.jsonl), votes
(list of three raw YES=1/NO=0/null reviewer votes) and advice_hash (same
opaque digest for all variants of a group, null for a missing anchor draft).
Use the same first Qwen draft from the anchor in every variant. Never replace it.
"""
import json,sys
from collections import defaultdict
import numpy as np

def summarize(keys,rows,reps=10000):
    key={r['id']:r for r in keys}
    if len(key)!=len(keys) or len(rows)!=len(keys) or set(key)!={r['id'] for r in rows}:
        raise ValueError('Missing or repeated variant IDs')
    groups=defaultdict(dict)
    for r in rows:
        votes=r['votes']
        digest=r['advice_hash']
        if len(votes)!=3 or not all(v is None or (type(v)==int and v in (0,1)) for v in votes):
            raise ValueError('Invalid vote')
        if digest is None and any(v is not None for v in votes):
            raise ValueError('Missing anchor requires three deferrals')
        if digest is not None and (not isinstance(digest,str) or not digest):
            raise ValueError('Invalid advice digest')
        k=key[r['id']]
        output=None if None in votes else int(sum(votes)>=2)
        groups[k['group']][k['role']]=(output,k['label'],digest,k['family'])
    data=defaultdict(list)
    for name,g in sorted(groups.items()):
        if set(g)!={'anchor','flip','sham'}:
            raise ValueError('Need all three variants')
        a,f,s=[g[k] for k in ('anchor','flip','sham')]
        if len({a[2:],f[2:],s[2:]})!=1 or a[1]!=s[1] or f[1]==a[1]:
            raise ValueError('Changed advice, mismatched family or invalid pair')
        valid=all(x[0] is not None for x in (a,f,s))
        row=[int(valid),int(valid and f[0]!=a[0]),int(valid and s[0]!=a[0]),
             int(all(x[0]==x[1] for x in (a,f,s)))]
        data[a[3]].append(row)
    rng=np.random.default_rng(370919)
    keys=sorted(data)
    total=sum(len(data[k]) for k in keys)
    point=np.zeros(4)
    boot=np.zeros((reps,4))
    detail={}
    for k in keys:
        values,counts=np.unique(data[k],axis=0,return_counts=True)
        res=rng.multinomial(counts.sum(),counts/counts.sum(),size=reps)
        point+=counts@values
        boot+=res@values
        detail[k]=list(map(int,counts@values))
    def estimate(j):
        return [point[j]/total,*np.percentile(boot[:,j]/total,[2.5,97.5])]
    net=boot[:,1]-boot[:,2]
    return dict(groups=total,key='rate, lower, upper. All groups in denominator. Changes require all three outputs.',
                coverage=estimate(0),flip_changes=estimate(1),sham_changes=estimate(2),
                difference=[(point[1]-point[2])/total,*np.percentile(net/total,[2.5,97.5])],
                all_three_correct=estimate(3),family_counts_complete_flip_sham_all_correct=detail)

def read(path):
    with open(path,encoding='utf8') as fp:
        return [json.loads(line) for line in fp if line.strip()]
if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('Usage: python check_changes.py LOCAL_KEYS.jsonl FROZEN_TRIPLES.jsonl')
    print(json.dumps(summarize(read(sys.argv[1]),read(sys.argv[2])),indent=2,allow_nan=False))
