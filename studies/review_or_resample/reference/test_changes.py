from check_changes import summarize
from stint_tables import examples,serialize,digest
import json
from pathlib import Path

def test_tables():
    tasks,local=examples()
    root=Path(__file__).resolve().parent
    assert serialize(tasks).encode()==(root/'tasks.jsonl').read_bytes()
    assert digest(serialize(local))==json.loads((root/'manifest.json').read_text())['files']['private_keys.jsonl']
    # All-perfect, constant, inverted and missing predictions are test fixtures only.
    for f,net,ok in [(lambda k:k,1,1),(lambda k:1,0,0),(lambda k:1-k,1,0),(lambda k:None,0,0)]:
        v=[dict(id=r['id'],advice_hash=r['group'],votes=[f(r['label'])]*3) for r in local]
        x=summarize(local,v,reps=200)
        assert x['difference'][0]==net and x['all_three_correct'][0]==ok
    v[0]['advice_hash']='wrong'
    try:
        summarize(local,v,reps=200)
    except ValueError:
        pass
    else:
        raise AssertionError('Digest drift went undetected')
    print('Passed 2,400 synthetic tasks, exact manifest, four policy fixtures and advice-integrity test.')
if __name__=='__main__':
    test_tables()
