#!/usr/bin/env python3
"""Sequential, resumable queue for imported corpora; no model/API work until inputs exist."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from raglab.io import write_json
from raglab.experiments.report import report


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--state',type=Path,default=ROOT/'outputs/public-study-v1/queue.json')
    parser.add_argument('--poll-seconds',type=float,default=15)
    parser.add_argument('--input-wait-seconds',type=float,default=7200)
    args=parser.parse_args()
    os.chdir(ROOT)
    args.state.parent.mkdir(parents=True,exist_ok=True)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    (args.state.parent/'queue.pid').write_text(str(os.getpid())+'\n')
    jobs=[
        {'id':'english-domains-v1','config':'configs/suites/english-domains-v1.toml','output':'outputs/english-domains-v1/run-01','external':True},
        {'id':'chinese-domains-v1','config':'configs/suites/chinese-domains-v1.toml','output':'outputs/chinese-domains-v1/run-01','external':False},
        {'id':'financebench-methods-v1','config':'configs/suites/financebench-methods-v1.toml','output':'outputs/financebench-methods-v1/run-01','external':False},
        {'id':'crud-methods-v1','config':'configs/suites/crud-methods-v1.toml','output':'outputs/crud-methods-v1/run-01','external':False},
        {'id':'lecardv2-methods-v1','config':'configs/suites/lecardv2-methods-v1.toml','output':'outputs/lecardv2-methods-v1/run-01','external':False},
        {'id':'duretrieval-cmteb-methods-v1','config':'configs/suites/duretrieval-cmteb-methods-v1.toml','output':'outputs/duretrieval-cmteb-methods-v1/run-01','external':False},
    ]
    state={'status':'running','jobs':jobs,'pid':os.getpid(),'scope':'Retrieval-only 50-question pilots; complete declared source collections; no paid API calls.'}
    def save():
        state['updated_at']=time.time();write_json(args.state,state)
        completed=[]
        for entry in jobs:
            for folder in sorted((ROOT/entry['output']/'runs').glob('*')):
                manifest=folder/'manifest.json'
                if manifest.exists() and read(manifest).get('status')=='complete':completed.append(folder)
        if completed:report(completed,ROOT/'reports/public-study-v1/comparison',overwrite=True)

    for job in jobs:
        marker=ROOT/job['output']/'suite-manifest.json'
        if marker.exists() and read(marker).get('status')=='complete':
            job['status']='complete';save();continue
        if job['external']:
            job['status']='waiting_for_active_suite';save()
            while True:
                existing=read(marker) if marker.exists() else {}
                status=existing.get('status')
                job['suite_status']=status
                if status in ('complete','failed','interrupted'):
                    job['status']=status;save();break
                save();time.sleep(args.poll_seconds)
            continue
        config=ROOT/job['config']
        # A missing config represents an explicitly pending dataset/encoder acquisition,
        # never permission to substitute synthetic data or shrink the corpus.
        wait_started=time.monotonic()
        while not config.exists() and time.monotonic()-wait_started<args.input_wait_seconds:
            job['status']='waiting_for_inputs';job['reason']='Waiting for verified dataset and encoder acquisition; see preparation-state.json';save();time.sleep(args.poll_seconds)
        if not config.exists():
            job['status']='pending_inputs';job['reason']='Dataset/encoder preparation did not produce a runnable config within wait limit';save();continue
        if marker.exists():
            job['status']='needs_new_output_path';job['reason']='Existing partial run is preserved; choose a new run path to reuse embedding checkpoints';save();continue
        job['status']='running';save()
        logfile=args.state.parent/f"{job['id']}.log"
        with logfile.open('a',encoding='utf-8') as stream:
            proc=subprocess.Popen([sys.executable,'-m','raglab','run-suite','--config',str(config),'--output',job['output'],'--debug'],stdout=stream,stderr=subprocess.STDOUT)
            job['pid']=proc.pid;job['log']=str(logfile);save()
            while proc.poll() is None:
                save();time.sleep(args.poll_seconds)
            job['exit_code']=proc.returncode
        job['status']='complete' if proc.returncode==0 else 'failed';save()
    completed=[]
    for job in jobs:
        runs=ROOT/job['output']/'runs'
        for folder in sorted(runs.glob('*')):
            manifest=folder/'manifest.json'
            if manifest.exists() and read(manifest).get('status')=='complete':completed.append(folder)
    if completed:
        report(completed,ROOT/'reports/public-study-v1/comparison',overwrite=True)
    state['status']='complete' if all(j['status']=='complete' for j in jobs) else 'finished_with_pending_or_failed_jobs'
    save()
    print(state['status'],flush=True)

if __name__=='__main__':main()
