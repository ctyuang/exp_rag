#!/usr/bin/env python3
"""Resume the authors' public candidate archive and validate it before publication."""
import json
import os
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
root=ROOT/'data/raw/lecardv2';root.mkdir(parents=True,exist_ok=True)
final=root/'candidates.archive';partial=root/'candidates.archive.partial'
url='https://drive.usercontent.google.com/download?id=1CqQ0ID5_9-qxaZm9TGLh38dVhLfYnl_C&export=download&confirm=t'
def validate(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            if archive.testzip():raise ValueError('ZIP CRC mismatch')
    else:
        with tarfile.open(path) as archive:
            count=sum(1 for member in archive if member.isfile())
            if count<55192:raise ValueError(f'Incomplete archive: {count} files')
if final.exists():
    try:validate(final);print('Candidate archive already complete',flush=True);raise SystemExit(0)
    except (EOFError,tarfile.TarError,zipfile.BadZipFile,ValueError):
        if partial.exists():raise RuntimeError('Both final and partial archives exist; inspect before resuming')
        final.rename(partial)
last_error=None
for attempt in range(6):
    try:
        offset=partial.stat().st_size if partial.exists() else 0
        request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
        with urllib.request.urlopen(request,timeout=60) as response:
            kind=response.headers.get('Content-Type','')
            if 'text/html' in kind:raise RuntimeError('Download returned an access/confirmation page')
            append=bool(offset and response.status==206)
            content_range=response.headers.get('Content-Range','')
            length=response.headers.get('Content-Length')
            expected=int(content_range.rsplit('/',1)[1]) if '/' in content_range else ((offset if append else 0)+int(length) if length else None)
            print('Transfer',attempt+1,'offset',offset,'status',response.status,'expected total',expected,flush=True)
            with partial.open('ab' if append else 'wb') as stream:
                while block:=response.read(1024*1024):stream.write(block)
        if expected is not None and partial.stat().st_size!=expected:raise ValueError('HTTP body ended before declared size')
        validate(partial);partial.replace(final)
        (root/'download-status.json').write_text(json.dumps({'status':'verified_complete_archive','bytes':final.stat().st_size,'source':url},indent=2)+'\n')
        print('Candidate archive verified',final.stat().st_size,flush=True);raise SystemExit(0)
    except Exception as error:
        last_error=f'{type(error).__name__}: {error}';print('Retry needed:',last_error,flush=True);time.sleep(2)
(root/'download-status.json').write_text(json.dumps({'status':'pending','error':last_error,'partial_bytes':partial.stat().st_size if partial.exists() else 0},indent=2)+'\n')
raise SystemExit(1)
