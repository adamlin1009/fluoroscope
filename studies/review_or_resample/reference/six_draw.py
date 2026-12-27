"""Local independent policy scorer. Requires Python 3.11+ and NumPy.
Use AFTER the joint prediction seal. See RUNBOOK.md for schema and estimands.
One source is the sampling unit. No model/network I/O. All effects in pp.
"""
from itertools import combinations, permutations
from collections import defaultdict
import json
import sys
import numpy as np

TRIPLES = np.array(list(combinations(range(6),3)))
ROUTES = np.array([list(permutations(t)) for t in TRIPLES])
EXTRA = TRIPLES[::-1]
assert np.all(np.sort(np.concatenate([TRIPLES,EXTRA],axis=1),axis=1)==np.arange(6))
PUBLIC=('tabfact','boolq','semtab','scitail','ruletaker')
WRITERS=('qwen','olmo')
SEED=730109

def binary(x):
    return x is None or (type(x) is int and x in (0,1))


def encode(rows, key, shape):
    a = np.asarray([r[key] for r in rows],dtype=object)
    if a.shape!=(len(rows),)+shape or not all(binary(x) for x in a.flat):
        raise ValueError('Expected binary or null values in '+key+' of shape '+str(shape))
    return np.array([-1 if x is None else x for x in a.flat],dtype=np.int8).reshape(a.shape)


def masses(v):
    """v[..., samples] coded as -1 missing, 0 wrong, 1 correct. Fair tie."""
    complete = (v>=0).all(-1)
    tally = 2*v.sum(-1)-v.shape[-1]
    return np.stack((complete*((tally>0)+0.5*(tally==0)),
                     complete*((tally<0)+0.5*(tally==0)),~complete),axis=-1)


def policies(w,r,b,h):
    """All inputs are correctness-coded, never raw YES/NO. Accept NumPy arrays."""
    n=len(w)
    if any(arr.shape!=(n,)+s or not np.isin(arr,(-1,0,1)).all()
           for arr,s in [(w,(6,)),(r,(3,6)),(b,(3,)),(h,())]):
        raise ValueError('Invalid input to policies')
    if ((w[:,None,:]<0)&(r>=0)).any():
        raise ValueError('A missing draft cannot have a review')
    v=w[:,TRIPLES]
    ok=(v>=0).all(2)
    split=ok & (v.min(2)!=v.max(2))
    writer=masses(v)
    spread=masses(r[:,np.arange(3),ROUTES]).mean(2)
    allsix=np.broadcast_to(masses(w)[:,None,:],writer.shape)
    blind=np.broadcast_to(masses(b)[:,None,:],writer.shape)
    solo=np.broadcast_to(masses(h[:,None])[:,None,:],writer.shape)
    shared=masses(r.transpose(0,2,1)).mean(1)
    sample5=np.mean([masses(w[:,np.concatenate((TRIPLES,EXTRA[:,ix]),axis=1)])
                     for ix in ((0,1),(0,2),(1,2))],axis=0)
    # Stop after the third matching vote. The fourth may settle a 2-1 split.
    # If any actually required draw fails, the policy defers immediately.
    stop5=np.zeros_like(writer)
    fourth=w[:,EXTRA]
    need5=split[:,:,None] & (fourth>=0) & (fourth!=(v.sum(2)>=2)[:,:,None])
    for i,j in permutations(range(3),2):
        vote5=masses(w[:,np.concatenate((TRIPLES,EXTRA[:,[i,j]]),axis=1)])
        stop5+=np.where((fourth[:,:,i]<0)[:,:,None],np.array([0.,0.,1.]),
                        np.where(need5[:,:,i,None],vote5,writer))/6
    def gate(dst):
        return np.where(split[:,:,None],dst,writer).mean(1)
    raw={
        'review':gate(spread), 'sample6':gate(allsix),'sample5':gate(sample5), 'stop5':gate(stop5),
        'fresh_panel':gate(blind),'one_expert':gate(solo),
        'writer3':writer.mean(1),'writer1':masses(w[:,:,None]).mean(1),
        'always_review':spread.mean(1),'always_shared':shared,
        'expert_alone':solo[:,0,:],'panel_alone':blind[:,0,:],
    }
    full=(w>=0).all(1)
    for p in ('sample5','stop5'):
        np.testing.assert_allclose(raw[p][full],raw['sample6'][full],atol=1e-12)
    for m in raw.values():
        if not np.allclose(m.sum(1),1):
            raise ValueError('Mass conservation failed')
    attr={'trigger':split.mean(1),'stop5_calls':3+split.mean(1)+need5.mean((1,2)),'valid':ok.mean(1),
          'complete':((r>=0).all((1,2)) & (w>=0).all(1)).astype(float)}
    # The complement is used solely to audit targeting. All six writer slots
    # must be valid. The panel still reads the original three drafts.
    pair=(w>=0).all(1)
    diff=split.astype(float)-split[:,::-1].astype(float)
    attr['paired']=pair.astype(float)
    attr['review_term']=pair*(diff*spread[:,:,0]).mean(1)
    attr['writer_term']=-1.0*pair*(diff*writer[:,:,0]).mean(1)
    attr['own_minus_other']=attr['review_term']+attr['writer_term']
    shadow=np.where(split[:,::-1,None],spread,writer).mean(1)
    np.testing.assert_allclose(attr['own_minus_other'],
                               pair*(raw['review'][:,0]-shadow[:,0]),atol=1e-12)
    attr['switch']=pair*(split!=split[:,::-1]).mean(1)
    # Exact expected mass of review successes on disagreements (per input).
    attr['review_split']=(split*spread[:,:,0]).mean(1)
    attr['sample_split']=(split*allsix[:,:,0]).mean(1)
    attr['writer_split']=(split*writer[:,:,0]).mean(1)
    return raw,attr


def block(rows):
    labels = encode(rows,'label',())
    if (labels<0).any():
        raise ValueError('Reference missing')
    def rel(k,s):
        values=encode(rows,k,s)
        y=labels.reshape((len(rows),)+(1,)*len(s))
        return np.where(values<0,-1,(values==y).astype(np.int8))
    return policies(rel('drafts',(6,)),rel('reads',(3,6)),rel('blind',(3,)),rel('solo',()))


def estimates(values):
    """Input shape (..., k). The ratio for random review is refitted per sample."""
    w=values['writer3']
    d=values['always_review']
    a=values['review']
    t=values['trigger']
    rate=np.divide(t,values['valid'],out=np.zeros_like(t),where=values['valid']>0)
    out={k:a-values[k] for k in ('sample6','sample5','stop5','writer3','fresh_panel',
                       'one_expert','always_review','expert_alone','writer1','panel_alone')}
    out['random']=a-(w+rate*(d-w))
    return out


def interval(pt,bs):
    l,h=100*np.percentile(bs,[2.5,97.5])
    return [float(100*pt),float(l),float(h)]


def run(rows, reps=10000, seed=SEED):
    by=defaultdict(dict)
    groups={}
    ids={}
    for v in rows:
        c,g,i,m=v['corpus'],v['group'],v['id'],v['writer']
        if not all(isinstance(k,str) and k.strip() for k in (c,g,i,m)):
            raise ValueError('Empty or invalid identifiers')
        if c not in (*PUBLIC,'stints') or m not in WRITERS:
            raise ValueError('Unexpected corpus or writer')
        if groups.setdefault(g,c)!=c:
            raise ValueError('Cross-corpus group contamination')
        if ids.setdefault(i,(g,v['label'],v['blind'],v['solo']))!=(g,v['label'],v['blind'],v['solo']):
            raise ValueError('Inconsistent group, label or blind calls')
        if i in by[c,m]:
            raise ValueError('Duplicate input and writer')
        by[c,m][i]=v
    if not rows:
        raise ValueError('Empty file')
    rng=np.random.default_rng(seed)
    out={'reps':reps,'seed':seed,'interval_key':'[estimate, lower, upper] percentage points, paired percentile',
         'by_task':{}}
    macros=defaultdict(list)
    for c in sorted({key[0] for key in by}):
        if set(by[c,'qwen'])!=set(by[c,'olmo']):
            raise ValueError('Both writers must cover the exact same tasks')
        names=sorted(by[c,'qwen'])
        gs=[ids[i][0] for i in names]
        gu,inv,counts=np.unique(gs,return_inverse=True,return_counts=True)
        inv=inv.reshape(-1)
        n=len(gu)
        if n<2 or (counts!=(3 if c=='stints' else 1)).any():
            raise ValueError('Need one item per group, or three for stints, and >=2 groups')
        def grouped(arr):
            return np.bincount(inv,weights=arr,minlength=n)/counts
        M=[]
        report={'groups':n,'inputs':len(gs),'writers':{}}
        for m in WRITERS:
            raw,aux=block([by[c,m][i] for i in names])
            overall={k:np.mean(v,axis=0).tolist() for k,v in raw.items()}
            avg={k:float(v.mean()) for k,v in aux.items()}
            rand=avg['trigger']/avg['valid'] if avg['valid'] else 0.
            overall['random']=((1-rand)*np.mean(raw['writer3'],axis=0)+
                               rand*np.mean(raw['always_review'],axis=0)).tolist()
            facts={'correct_wrong_defer':overall,'rates':avg,'conditional_rate':rand,
                   'nominal_review_or_sample6_calls':3+3*avg['trigger']}
            for k in ('own_minus_other','writer_term','review_term','switch'):
                facts[k+'_valid6']=avg[k]/avg['paired'] if avg['paired'] else None
            for k in ('writer_split','review_split','sample_split'):
                facts[k+'_conditional']=avg[k]/avg['trigger'] if avg['trigger'] else None
            report['writers'][m]=facts
            cols={**{k:v[:,0] for k,v in raw.items()},**aux}
            keys=list(cols)
            M.append(np.stack([grouped(cols[k]) for k in keys],axis=1))
        # The same resampled source indices are used for both writers and all policies.
        flat=np.stack(M,axis=1).reshape(n,-1)
        z=[flat.mean(0,keepdims=True)]
        for base in range(0,reps,250):
            freq=rng.multinomial(n,np.full(n,1/n),size=min(reps-base,250))
            z.append(freq@flat/n)
        avg=np.concatenate(z).reshape(reps+1,2,len(keys))
        effects=estimates({k:avg[:,:,j] for j,k in enumerate(keys)})
        for i,m in enumerate(WRITERS):
            report['writers'][m]['review_minus_pp']={k:interval(x[0,i],x[1:,i]) for k,x in effects.items()}
        report['both_writers_review_minus_pp']={}
        for k,v in effects.items():
            w=v.mean(1)
            report['both_writers_review_minus_pp'][k]=interval(w[0],w[1:])
            if c in PUBLIC:
                macros[k].append(v)
        out['by_task'][c]=report
    if set(PUBLIC)<=set(out['by_task']):
        out['five_task_review_minus_pp']={}
        for k,vals in macros.items():
            x=np.mean(vals,axis=0)
            out['five_task_review_minus_pp'][k]={
                who:interval(eff[0],eff[1:]) for who,eff in
                [('equal_writers',x.mean(1)),('qwen',x[:,0]),('olmo',x[:,1])]}
    else:
        out['notice']='Missing public tasks. No five-task estimate reported.'
    return out

if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python six_draw.py FROZEN_JOIN.jsonl')
    with open(sys.argv[1],encoding='utf8') as f:
        print(json.dumps(run([json.loads(line) for line in f if line.strip()]),indent=2,allow_nan=False))
