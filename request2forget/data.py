from __future__ import annotations
import csv
import datetime as dt
import json
import shutil
import sqlite3
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
import pandas as pd
from .common import atomic_json, digest, file_hash, ordered, read_jsonl, root, write_jsonl

COLUMNS = ['record_id', 'owner', 'item', 'item_name', 'date', 'rating', 'categories', 'kind', 'split']


def download_movielens(destination: str) -> None:
    target = Path(destination)
    if (target / 'ratings.dat').exists(): return
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.parent / 'ml-1m.zip'
    urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', archive)
    with zipfile.ZipFile(archive) as z:
        # Only fixed, expected members are extracted; no arbitrary archive paths.
        target.mkdir(exist_ok=True)
        for name in ['ratings.dat', 'movies.dat', 'users.dat', 'README']:
            member = 'ml-1m/' + name
            if member in z.namelist():
                with z.open(member) as src, open(target / name, 'wb') as out:
                    shutil.copyfileobj(src, out)


def iter_movielens(path: Path):
    movies = {}
    with open(path / 'movies.dat', encoding='latin1') as f:
        for line in f:
            iid, title, genres = line.rstrip('\n').split('::')
            movies[iid] = (title, genres.split('|'))
    with open(path / 'ratings.dat', encoding='latin1') as f:
        for line_no, line in enumerate(f):
            uid, iid, rating, timestamp = line.rstrip('\n').split('::')
            title, genres = movies[iid]
            yield dict(record_id=f'ml:{line_no}', owner=f'u:{uid}', item=f'i:{iid}',
                       item_name=title, date=dt.datetime.fromtimestamp(int(timestamp), dt.timezone.utc).date().isoformat(),
                       rating=float(rating), categories=genres, kind='rating')


def yelp_files(path: Path):
    def choose(stem):
        for suffix in ['.json','.jsonl']:
            candidate=path/(stem+suffix)
            if candidate.exists():return candidate
        return path/(stem+'.json')
    return choose('yelp_academic_dataset_business'),choose('yelp_academic_dataset_review')


def iter_yelp(path: Path):
    business,review=yelp_files(path)
    if not business.exists() or not review.exists():
        raise FileNotFoundError(f'Provide official Yelp business and review JSON files in {path}. Accept the provider terms yourself; this package does not redistribute Yelp.')
    names = {}
    with open(business, encoding='utf8') as f:
        for line in f:
            b = json.loads(line)
            # Public business disambiguation, never invented users or review dates.
            address = ', '.join(str(b.get(k, '')).strip() for k in ['address', 'city', 'state'] if b.get(k))
            name = b['name'] + (f' [{address}]' if address else '')
            names[b['business_id']] = (name, [v.strip() for v in (b.get('categories') or '').split(',') if v.strip()])
    with open(review, encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            if r['business_id'] not in names: continue
            name, cats = names[r['business_id']]
            yield dict(record_id='yr:' + r['review_id'], owner='u:' + r['user_id'],
                       item='i:' + r['business_id'], item_name=name,
                       date=r['date'][:10], rating=float(r['stars']), categories=cats,
                       kind='review')


def iter_demo():
    for user in range(12):
        for j in range(10):
            item = (3 * user + j) % 16
            # Duplicate pair in two different years intentionally retained.
            for repeat in range(2 if j == 0 else 1):
                yield dict(record_id=f'd:{user}:{j}:{repeat}', owner=f'u:{user}', item=f'i:{item}',
                           item_name=f'Fictional Cafe {chr(65+item)}',
                           date=f'{2019+(j+repeat)%3}-{1+j%12:02d}-15',
                           rating=float(1+j%5), categories=['Cafe', 'Tea' if item%2 else 'Food'], kind='review')


def assign_splits(rows: list[dict], seed: int) -> None:
    # All parallel records for a user-item pair stay in one split.
    for r in rows:
        v = int(digest([seed, r['owner'], r['item']], 8), 16) / 2**32
        r['split'] = 'train' if v < .8 else ('val' if v < .9 else 'test')


def prepare_dataset(cfg: dict, name: str) -> None:
    settings = cfg['datasets'][name]
    if '${' in str(settings['path']): raise RuntimeError('Set YELP_DIR to the official extracted Yelp dataset directory.')
    path = Path(settings['path'])
    loader = {'movielens': iter_movielens, 'yelp': iter_yelp}.get(name)
    factory = (lambda: iter_demo()) if name == 'demo' else lambda: loader(path)
    if loader is None and name != 'demo': raise ValueError(f'Unsupported dataset {name}')
    # First pass counts owners, second chooses item universe, third materializes all records
    # within the declared induced universe. No truncation after a request has been selected.
    counts = Counter(r['owner'] for r in factory())
    eligible = [u for u, c in counts.items() if c >= settings.get('min_interactions', 1)]
    selected = ordered(eligible, cfg['seed'])
    if settings.get('max_users', 0): selected = selected[:settings['max_users']]
    users = set(selected)
    item_counts = Counter(r['item'] for r in factory() if r['owner'] in users)
    items = ordered(item_counts, cfg['seed'] + 1)
    if settings.get('max_items', 0): items = items[:settings['max_items']]
    items = set(items)
    rows = [r for r in factory() if r['owner'] in users and r['item'] in items]
    if not rows: raise ValueError(f'Empty selected graph for {name}')
    ids = [r['record_id'] for r in rows]
    if len(ids) != len(set(ids)): raise ValueError('Duplicate record IDs; source records cannot be silently merged.')
    rows.sort(key=lambda r: r['record_id'])
    assign_splits(rows, cfg['seed'])
    out = root(cfg, 'data', name)
    write_jsonl(out / 'records.jsonl', rows)
    build_db(rows, out / 'records.sqlite')
    raw = {}
    if name != 'demo':
        files = ['movies.dat', 'ratings.dat'] if name == 'movielens' else [p.name for p in yelp_files(path)]
        raw = {fn: file_hash(path / fn) for fn in files}
    atomic_json(out / 'manifest.json', dict(dataset=name, records=len(rows), users=len({r['owner'] for r in rows}),
        items=len({r['item'] for r in rows}), logical_pairs=len({(r['owner'],r['item']) for r in rows}),
        source_hashes=raw, registry_sha256=file_hash(out/'records.jsonl'), sampling=settings,
        split_policy='stable owner-item group hash 80/10/10; parallel records share split',
        scope='complete within declared sampled application graph, not full source-service data',
        metadata='public item descriptors only; no review text or user profile names retained'))


def build_db(rows: list[dict], path: Path | None = None) -> sqlite3.Connection:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists(): path.unlink()
    con = sqlite3.connect(str(path) if path else ':memory:')
    con.execute('CREATE TABLE records(record_id TEXT PRIMARY KEY, owner TEXT, item TEXT, item_name TEXT, date TEXT, rating REAL, categories TEXT, kind TEXT, split TEXT)')
    con.executemany('INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?)', [tuple(json.dumps(r[k],ensure_ascii=False) if k=='categories' else r.get(k) for k in COLUMNS) for r in rows])
    con.execute('CREATE INDEX owner_index ON records(owner)')
    con.execute('CREATE INDEX item_index ON records(item)')
    con.commit()
    if path: con.close(); return None
    return con


def records(cfg, dataset):
    from .common import read_json
    path=root(cfg,'data',dataset,'records.jsonl')
    manifest=root(cfg,'data',dataset,'manifest.json')
    if manifest.exists() and file_hash(path)!=read_json(manifest)['registry_sha256']:
        raise RuntimeError('Prepared record registry changed; do not mix results from different graphs')
    return read_jsonl(path)
