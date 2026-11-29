#!/usr/bin/env python3
"""Durable resumable download for the approved selected-PDF text adaptations."""
import json,os,threading,time
from pathlib import Path
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT','15')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','60')
from huggingface_hub import hf_hub_download
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
plan=json.loads((ROOT/'outputs/data-preparation/finragbench-download-plan.json').read_text())
files=['pdfs_for_QA/pdf_ch.tar.gz','pdfs_for_QA/pdf_en.tar.gz']
expected={row['path']:row['size'] for row in plan['files'] if row['path'] in files}
state={'status':'downloading','scope':'Approved selected-PDF text adaptations only; official visual corpus not downloaded',
       'revision':plan['sha'],'expected_bytes':expected,'files':{},'pid':os.getpid()}
statepath=ROOT/'outputs/public-study-v1/finrag-download.json';stop=threading.Event()

def heartbeat():
    while not stop.is_set():
        completed=sum((ROOT/'data/raw/finragbench-v'/name).stat().st_size for name in files if (ROOT/'data/raw/finragbench-v'/name).exists())
        partials=list((ROOT/'data/raw/finragbench-v/.cache/huggingface/download/pdfs_for_QA').glob('*.incomplete'))
        partial_bytes=0
        for path in partials:
            try:partial_bytes+=path.stat().st_size
            except FileNotFoundError:pass
        state['downloaded_pdf_bytes_visible']=completed+partial_bytes
        state['updated_at']=time.time()
        temporary=statepath.with_suffix('.json.partial');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(statepath)
        stop.wait(15)
thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
try:
    for filename in files:
        state['current_file']=filename
        for attempt in range(1,31):
            state['attempt']=attempt
            try:
                path=Path(hf_hub_download('zhaosuifeng/FinRAGBench-V',filename,repo_type='dataset',revision=plan['sha'],local_dir=ROOT/'data/raw/finragbench-v'))
                if path.stat().st_size!=expected[filename]:raise ValueError('Final archive size does not match publisher metadata')
                state['files'][filename]={'status':'downloaded','bytes':path.stat().st_size};state.pop('last_error_type',None)
                print('Archive downloaded and size-verified:',filename,path.stat().st_size,flush=True);break
            except Exception as error:
                state['last_error_type']=type(error).__name__
                print('Resumable PDF transfer retry',filename,attempt,type(error).__name__,flush=True)
                status=getattr(getattr(error,'response',None),'status_code',None)
                if status in (401,403):state['status']='blocked_by_source_access';raise
                time.sleep(min(60,attempt*5))
        else:state['status']='pending_after_retries';raise RuntimeError('PDF download remains incomplete after resumable retries')
    state['status']='downloaded'
    (ROOT/'outputs/data-preparation/finrag-pdf-archives-ready.json').write_text(json.dumps({'revision':plan['sha'],'archives':files},indent=2)+'\n')
finally:
    stop.set();thread.join(timeout=20);state['updated_at']=time.time();statepath.write_text(json.dumps(state,indent=2)+'\n')
