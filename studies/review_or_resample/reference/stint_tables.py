"""Generate 800 groups of three matched, synthetic table-verification inputs.

Run locally with Python 3.11+ via 'python stint_tables.py NEW_DIRECTORY'.
Only tasks.jsonl is suitable for a generation worker. Neither IDs nor group names
belong in a prompt. The local keys and pair map stay sealed until all predictions
are committed. Use a separate smaller development fixture for plumbing tests.
"""
import csv
import hashlib
import io
import json
import random
import sqlite3
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

SEED = 4820137
KINDS = ('sum', 'wins', 'best', 'count', 'spread')
NAMES = ('Harbor', 'Cedar', 'Juniper', 'Coast', 'Summit', 'Meadow',
         'Birch', 'Dune', 'Alpine', 'Forest', 'Slate', 'River')
HEAD = ('car', 'team', 's1', 's2', 's3')
def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def present(rows):
    return '|'.join(HEAD) + '\n' + '\n'.join('|'.join(map(str,row)) for row in rows)


def score(rows, kind, team):
    values = [row[2:] for row in rows if row[1] == team]
    if kind == 'sum':
        return sum(map(sum, values))
    if kind == 'wins':
        return sum(min(row[2+k] for row in rows if row[1]==team) ==
                   min(row[2+k] for row in rows) for k in range(3))
    if kind == 'best':
        return min(map(sum,values))
    if kind == 'count':
        return sum(x < 90 for v in values for x in v)
    if kind == 'spread':
        totals = list(map(sum,values))
        return max(totals) - min(totals)
    raise ValueError(kind)


def sql_check(table, kind, teams, db):
    # Independent computation from rendered evidence, after rebuilding typed rows.
    parsed = list(csv.DictReader(io.StringIO(table), delimiter='|'))
    db.execute('DELETE FROM runs')
    db.executemany('INSERT INTO runs VALUES (?,?,?,?,?)',
                   [[r[k] for k in HEAD] for r in parsed])
    expr = dict(sum='sum(s1+s2+s3)', best='min(s1+s2+s3)',
                count='sum((s1<90)+(s2<90)+(s3<90))',
                spread='max(s1+s2+s3)-min(s1+s2+s3)')
    if kind == 'wins':
        winners = [db.execute('SELECT team FROM runs ORDER BY '+c+' LIMIT 1').fetchone()[0]
                   for c in ('s1','s2','s3')]
        return tuple(winners.count(t) for t in teams)
    return tuple(db.execute('SELECT '+expr[kind]+' FROM runs WHERE team=?',(t,)).fetchone()[0]
                 for t in teams)


def claim(kind,a,b):
    return {
      'sum': f'The sum of all 12 stint times for {a} is lower than the sum for {b}.',
      'wins': f'{a} records the fastest individual time in more of the three stint columns than {b}.',
      'best': f'The lowest three-stint total by any car on {a} is lower than the lowest such total on {b}.',
      'count': f'{a} has more individual stint times strictly under 90 seconds than {b}.',
      'spread': f'The difference between the largest and smallest three-stint car totals is greater for {a} than for {b}.'
    }[kind]


def truth(v, kind):
    return int(v[0] < v[1] if kind in ('sum','best') else v[0] > v[1])


def examples(n=800, seed=SEED):
    if n < 10 or n % 10:
        raise ValueError('Use a positive multiple of ten groups.')
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE runs (car INTEGER UNIQUE, team TEXT, s1 INTEGER, s2 INTEGER, s3 INTEGER)')
    inputs, private, seen = [], [], set()
    for i in range(n):
        rng = random.Random(digest(f'{seed}/group/{i}'))
        kind, desired = KINDS[i%5], (i//5)%2
        for _ in range(5000):
            teams = rng.sample(NAMES,2)
            cars = rng.sample(range(10,100),8)
            cols = [rng.sample(range(70,110),8) for _ in range(3)]
            rows = [[cars[j],teams[j%2]] + [col[j] for col in cols] for j in range(8)]
            rng.shuffle(rows)
            def outcome(rs):
                v = tuple(score(rs,kind,t) for t in teams)
                return None if v[0]==v[1] else truth(v,kind)
            if outcome(rows) != desired:
                continue
            c = rng.randrange(2,5)
            choices = {0:[],1:[]}
            for j,k in combinations(range(8),2):
                if rows[j][1]==rows[k][1]:
                    continue
                rr = [r.copy() for r in rows]
                rr[j][c],rr[k][c] = rr[k][c],rr[j][c]
                y = outcome(rr)
                if y is not None:
                    choices[y].append(rr)
            if choices[0] and choices[1]:
                break
        else:
            raise RuntimeError('No eligible perturbations for this seed')
        g = digest('pair/'+present(rows))[:24]
        worlds = {'anchor':rows, 'flip':rng.choice(choices[1-desired]),
                  'sham':rng.choice(choices[desired])}
        for role,data in worlds.items():
            t = present(data)
            v = tuple(score(data,kind,k) for k in teams)
            assert v == sql_check(t,kind,teams,db) and v[0] != v[1]
            y = truth(v,kind)
            assert y == (desired ^ (role=='flip'))
            edits = [(j,k) for j in range(8) for k in range(5) if data[j][k]!=rows[j][k]]
            if role!='anchor':
                assert len(edits)==2 and {k for j,k in edits}=={c}
                assert sorted(row[c] for row in data)==sorted(row[c] for row in rows)
                assert len({data[j][1] for j,k in edits})==2
            assert t not in seen
            seen.add(t)
            q = claim(kind,*teams)
            task = ('Each car ran three stints. All times in s1, s2 and s3 are in seconds. '
                    'Lower times are faster.\n'+t+'\nClaim: '+q+
                    '\nIs the claim true according to the table?')
            uid = 'stint-'+digest(task)[:24]
            inputs.append(dict(id=uid,task=task))
            private.append(dict(id=uid,group=g,role=role,family=kind,label=y))
    db.close()
    assert len(set(x['id'] for x in inputs))==3*n
    assert len(set(x['group'] for x in private))==n
    counts=Counter((x['family'],x['role'],x['label']) for x in private)
    assert len(counts)==30 and set(counts.values())=={n//10}
    return sorted(inputs,key=lambda r:r['id']), sorted(private,key=lambda r:r['id'])


def serialize(records):
    return ''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in records)


def main():
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python stint_tables.py NEW_DIRECTORY or --self-test')
    a,b=examples()
    meta={'seed':SEED,'groups':800,'items':len(a),'files':{}}
    data={'tasks.jsonl':serialize(a),'private_keys.jsonl':serialize(b)}
    for k,v in data.items():
        meta['files'][k]=digest(v)
    if sys.argv[1]!='--self-test':
        out=Path(sys.argv[1])
        out.mkdir(parents=True,exist_ok=False)
        for k,v in data.items():
            (out/k).write_bytes(v.encode())
        (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
