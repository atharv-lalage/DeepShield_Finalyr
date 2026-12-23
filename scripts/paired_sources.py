"""Fetch bounded, attributed research samples from public, pinned dataset viewer rows."""
import hashlib
import io
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path('data/raw/paired-v1')
OPEN = 'ComplexDataLab/OpenFake'
SYN = 'willalexm/synthetic-identity-faces'
FAIR = 'HuggingFaceM4/FairFace'
REV = {OPEN:'d55c35d7425ae688a161c5026000352e0e91d331',
       SYN:'ee3af7a4c93987f58db492149715ed6236c10729',
       FAIR:'54d573cdb8b5af490ba8da9da2799628f6e5c496'}


def fetch(url, version=None):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                if version and response.headers.get('X-Revision') != version:
                    raise ValueError("Viewer revision changed")
                data = response.read(12000001)
                if len(data)>12000000:
                    raise ValueError("Oversize")
                return data
        except OSError as exc:
            if getattr(exc,"code",None)==422:
                raise
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def page(ds, cfg, offset):
    url = ('https://datasets-server.huggingface.co/rows?dataset=' + ds.replace('/','%2F') +
           f'&config={cfg}&split=train&offset={offset}&length=100')
    try:
        data = json.loads(fetch(url,REV[ds]))
    except urllib.error.HTTPError as exc:
        if exc.code != 422:
            raise
        print(ds,offset,'viewer scan limit, skipping this page')
        return
    for item in data['rows']:
        i = item['row_idx']
        meta = dict(source=f'https://huggingface.co/datasets/{ds}/viewer/{cfg}/train?row={i}',
                    version=REV[ds], row_index=i)
        yield item['row'],meta,data['features']


def image(asset, name, meta):
    url = asset['src']
    if not url.startswith('https://datasets-server.huggingface.co/'):
        raise ValueError("Unexpected host")
    target = ROOT / (name+'.png')
    sidecar = ROOT / (name+'.json')
    if sidecar.exists():
        saved = json.loads(sidecar.read_text(encoding='utf8'))
        if (saved['source']!=meta['source'] or saved['version']!=meta['version'] or
                hashlib.sha256(target.read_bytes()).hexdigest()!=saved['expected_sha256']):
            raise ValueError('Unexpected cached data')
        return saved
    data = fetch(url)
    with Image.open(io.BytesIO(data)) as im:
        if im.width*im.height>16000000:
            raise ValueError('Image too large')
        im = im.convert('RGB')
        im.thumbnail((512,512),Image.Resampling.LANCZOS)
        with target.open('xb') as f:
            im.save(f,format='PNG')
    row = dict(meta,path=target.name,expected_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
               processing='HF viewer preview, RGB PNG, long edge capped at 512')
    with sidecar.open('x',encoding='utf8') as f:
        json.dump(row,f)
    return row


def obtain(job):
    r,m = job
    i=m['row_index']
    if m['dataset']=='OpenFake':
        original=image(r['source_image'],f'open{i}-original',dict(m,label='real',
            kind='source photo',license=r['source_license_url'],label_source='OpenFake source image, presumed photographic'))
        edited=image(r['image'],f'open{i}-edit',dict(m,label='fake',kind='AI edit',license=r['license'],
            label_source='OpenFake supplement_edit label and edit metadata'))
        return [original,edited]
    return [image(r['image'],f"{m['dataset']}{i}",m)]


def jobs(expanded=False):
    limit = 480 if expanded else 288
    used=set()
    for off in (range(1000,156000,3000) if expanded else range(0,156000,6000)):
        if len(used)>=limit: break
        added=0
        for r,m,_ in page(OPEN,'supplement_edit',off):
            if r['source_dataset'] not in ('ffhq','yfcc15m') or r['label']!='fake':
                continue
            license_url = r['source_license_url'] or ''
            if ('creativecommons.org/licenses/by' not in license_url or '-nd' in license_url
                    or not r['license'].startswith('CC BY') or not r['source_image']):
                continue
            if not r['source_sha256'] or r['source_sha256'] in used:
                continue
            used.add(r['source_sha256'])
            yield r,dict(m,dataset='OpenFake',source_ids=[r['source_sha256'],str(r['source_dataset'])+':'+str(r['source_id'])],
                credit=r['source_author'] or 'OpenFake via '+r['source_dataset'],source_page=r['source_page_url'],
                source_collection=r['source_dataset'],original_license=license_url,
                edit_model=r['model'],edit_type=r['edit_type'],row_id=r['row_id'])
            added+=1
            if added==24 or len(used)==limit:
                break
    counts=Counter()
    for off in (range(22000,26000,100) if expanded else range(10000,12000,100)):
        for r,m,features in page(FAIR,'1.25',off):
            group=features[3]['type']['names'][r['race']]
            quota = (70 if group=='Indian' else 20) if expanded else 10
            if r['age']<3 or counts[group]>=quota:
                continue
            counts[group]+=1
            yield r,dict(m,dataset='FairFace',label='real',kind='photograph',license='CC-BY-4.0',
                label_source='FairFace photograph, presumed real',credit='Karkkainen and Joo via HuggingFaceM4',
                annotation_source='FairFace 1.25 race field, curator annotation',group=group,verified_annotation=True)
        if sum(counts.values())==(190 if expanded else 70):
            break
    identities=set()
    for off in (range(800,42000,1400) if expanded else range(0,40000,1400)):
        for r,m,_ in page(SYN,'default',off):
            if not r['is_base'] or r['identity'] in identities:
                continue
            identities.add(r['identity'])
            yield r,dict(m,dataset='SyntheticIdentity',label='fake',kind='generated portrait',license='CC-BY-4.0',
                label_source='Synthetic Identity Faces generated base image',credit='willalexm, Synthetic Identity Faces',
                identity_ids=['synthetic:'+r['identity']])
            if len(identities)==(90 if expanded else 70):
                return


def main():
    global ROOT
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--expanded',action='store_true')
    args=parser.parse_args()
    if args.expanded:
        ROOT=Path('data/raw/frequency-v1')
    ROOT.mkdir(exist_ok=True,parents=True)
    if (ROOT/'records.json').exists():
        raise FileExistsError('Records already prepared')
    rows=[]
    with ThreadPoolExecutor(5) as pool:
        batch=[]
        def flush():
            for result in pool.map(obtain,batch):
                rows.extend(result)
            batch.clear()
            print(len(rows),'images',flush=True)
        for job in jobs(args.expanded):
            batch.append(job)
            if len(batch)==24:
                flush()
        flush()
    with (ROOT/'records.json').open('x',encoding='utf8') as f:
        json.dump(rows,f,indent=2)


if __name__=='__main__':
    main()
