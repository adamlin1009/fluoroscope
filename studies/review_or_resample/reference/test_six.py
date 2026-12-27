"""Brute-force policy checks using invented examples. Run 'python test_six.py'."""
import itertools
import json
import numpy as np
import six_draw as s

def tally(seq):
    if -1 in seq:
        return (0.,0.,1.)
    votes=2*sum(seq)-len(seq)
    if votes==0:
        return (.5,.5,0.)
    return (float(votes>0),float(votes<0),0.)


def slow(w,r,blind,expert):
    results=[]
    cost=[]
    shadow=[]
    for perm in itertools.permutations(range(6)):
        votes=[w[j] for j in perm]
        prefix=votes[:3]
        calls=3
        route=[r[k][j] for k,j in enumerate(perm[:3])]
        base=tally(prefix)
        switch=len(set(prefix))==2 and -1 not in prefix
        other=len(set(votes[3:]))==2 and -1 not in votes[3:]
        end=3
        if switch:
            end=4
            if -1 not in votes[:4] and votes[:4].count(1)==2:
                end=5
        cost.append(end)
        outcomes=[tally(route) if switch else base,
                  tally(votes) if switch else base,tally(votes[:5]) if switch else base,
                  tally(votes[:end]),tally(blind) if switch else base,
                  tally([expert]) if switch else base,base,
                  tally([votes[0]]),tally(route),tally([row[perm[0]] for row in r]),
                  tally([expert]),tally(blind)]
        results.append(outcomes)
        shadow.append(outcomes[0][0]-(tally(route) if other else base)[0])
    keys=['review','sample6','sample5','stop5','fresh_panel','one_expert',
          'writer3','writer1','always_review','always_shared','expert_alone','panel_alone']
    return dict(zip(keys,np.mean(results,axis=0))),np.mean(cost),np.mean(shadow)


def test_all():
    rng=np.random.default_rng(62003)
    writers=list(itertools.product((0,1),repeat=6))
    writers.extend(rng.choice([-1,0,1],size=(80,6),p=[.11,.46,.43]).tolist())
    n=len(writers)
    w=np.asarray(writers)
    r=rng.integers(0,2,size=(n,3,6))
    r[64:]=rng.choice([-1,0,1],size=(80,3,6),p=[.09,.45,.46])
    r=np.where(w[:,None,:]<0,-1,r)
    b=rng.integers(-1,2,size=(n,3))
    h=rng.integers(-1,2,size=n)
    raw,aux=s.policies(w,r,b,h)
    for i in range(n):
        v,z,x=slow(w[i].tolist(),r[i].tolist(),b[i].tolist(),int(h[i]))
        assert set(raw)==set(v)
        for k in v:
            np.testing.assert_allclose(raw[k][i],v[k],atol=1e-11)
        np.testing.assert_allclose(z,aux['stop5_calls'][i],atol=1e-11)
        if -1 not in w[i]:
            np.testing.assert_allclose(x,aux['own_minus_other'][i],atol=1e-11)
    # If all readers just copy their assigned drafts, review equals majority.
    x,_=s.policies(w,np.tile(w[:,None,:],(1,3,1)),b,h)
    np.testing.assert_allclose(x['review'],x['writer3'])
    # Score a matched two-writer, six-corpus fixture, with repeated group IDs for triples.
    rows=[]
    for c in (*s.PUBLIC,'stints'):
        for i in range(12):
            for j,m in enumerate(s.WRITERS):
                g=i//3 if c=='stints' else i
                rows.append(dict(id=c+str(i),group=c+'/'+str(g),corpus=c,writer=m,label=i%2,
                            drafts=w[i+j].tolist(),reads=r[i+j].tolist(),blind=[0,1,1],solo=0))
    a=s.run(rows,100)
    assert json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(s.run(rows[::-1],100),sort_keys=True)
    assert a['by_task']['stints']['groups']==4
    for corrupt in [rows[:-1],rows+rows[:1],[dict(rows[0],label=None)]+rows[1:]]:
        try:
            s.run(corrupt,10)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid fixture was accepted')
    print('Passed 144 grids x 720 orders, 12 policies, early stopping, complementary triggers, pairing and input checks.')

if __name__=='__main__':
    test_all()
