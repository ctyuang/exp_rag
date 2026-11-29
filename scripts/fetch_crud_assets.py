#!/usr/bin/env python3
"""Resume and checksum the author-provided CRUD files from captured GitHub inventories."""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def git_digest(path):
    result=hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        while block:=stream.read(1024*1024):result.update(block)
    return result.hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--attempts',type=int,default=4);parser.add_argument('--only',nargs='*');args=parser.parse_args()
    os.chdir(ROOT);root=ROOT/'data/raw/crud-rag';statuses=[]
    rows=[]
    for inventory in ('crud-questions-inventory.json','crud-loaders-inventory.json','crud-docs-inventory.json'):
        rows.extend(json.loads((ROOT/'outputs/data-preparation'/inventory).read_text()))
    for row in rows:
        if row['type']!='file' or (args.only and row['name'] not in args.only):continue
        target=root/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.stat().st_size==row['size'] and git_digest(target)==row['sha']:
            statuses.append({'file':row['path'],'status':'verified'});continue
        partial=target.with_name(target.name+'.partial');error=None
        for attempt in range(args.attempts):
            try:
                offset=partial.stat().st_size if partial.exists() else 0
                if offset>=row['size']:
                    if offset==row['size'] and git_digest(partial)==row['sha']:partial.replace(target);break
                    offset=0
                headers={'Range':f'bytes={offset}-'} if offset else {}
                # Pin the raw URL to the captured repository revision rather than mutable main.
                url=row['download_url'].replace('/main/','/1aace383994e1f68efa12cf2a8e2dadfb4102ceb/')
                with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60) as response:
                    append=offset and response.status==206
                    with partial.open('ab' if append else 'wb') as stream:
                        while block:=response.read(1024*1024):stream.write(block)
                if partial.stat().st_size!=row['size']:raise ValueError('Incomplete transfer')
                if git_digest(partial)!=row['sha']:raise ValueError('Git blob SHA mismatch')
                partial.replace(target);error=None;break
            except Exception as failure:
                error=f'{type(failure).__name__}: {failure}'
                print(row['path'],'retry',attempt+1,error,flush=True);time.sleep(min(10,attempt+1))
        status='verified' if target.exists() and target.stat().st_size==row['size'] and git_digest(target)==row['sha'] else 'pending'
        statuses.append({'file':row['path'],'status':status,'last_error':error});print(row['path'],status,flush=True)
    destination=ROOT/'outputs/data-preparation/crud-download-status.json'
    destination.write_text(json.dumps(statuses,indent=2)+'\n')
    raise SystemExit(0 if all(r['status']=='verified' for r in statuses) else 1)

if __name__=='__main__':main()
