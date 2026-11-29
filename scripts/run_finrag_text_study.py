#!/usr/bin/env python3
"""Run approved text adaptations after the main queue; never launch the visual benchmark."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from raglab.io import write_json
from raglab.experiments.report import report


def main():
    os.chdir(ROOT);statefile=ROOT/'outputs/public-study-v1/finrag-text-queue.json'
    state={'status':'waiting_for_main_queue','scope':'Approved text-only selected-PDF adaptation; official visual benchmark remains pending',
           'jobs':[{'language':lang,'config':f'configs/suites/finrag-text-{lang}-methods-v1.toml','output':f'outputs/finrag-text-{lang}-methods-v1/run-01'} for lang in ('zh','en')]}
    def save():state['updated_at']=time.time();write_json(statefile,state)
    save();deadline=time.monotonic()+7*24*3600
    while time.monotonic()<deadline:
        marker=ROOT/'outputs/public-study-v1/queue.json'
        if marker.exists() and json.loads(marker.read_text()).get('status')!='running':break
        save();time.sleep(30)
    else:state['status']='pending_main_queue';save();return
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for job in state['jobs']:
        config=ROOT/job['config'];start=time.monotonic()
        while not config.exists() and time.monotonic()-start<48*3600:
            job['status']='waiting_for_pdf_import';save();time.sleep(30)
        if not config.exists():job['status']='pending_inputs';save();continue
        marker=ROOT/job['output']/'suite-manifest.json'
        if marker.exists():
            job['status']=json.loads(marker.read_text()).get('status');save();continue
        state['status']='running';job['status']='running';save()
        logfile=ROOT/f"outputs/public-study-v1/finrag-text-{job['language']}.log"
        with logfile.open('a') as stream:
            proc=subprocess.Popen([sys.executable,'-m','raglab','run-suite','--config',str(config),'--output',job['output'],'--debug'],stdout=stream,stderr=subprocess.STDOUT)
            while proc.poll() is None:save();time.sleep(30)
        job['exit_code']=proc.returncode;job['status']='complete' if proc.returncode==0 else 'failed';save()
    roots=[ROOT/j['output'] for j in state['jobs']]
    mainfile=ROOT/'outputs/public-study-v1/queue.json'
    if mainfile.exists():roots.extend(ROOT/j['output'] for j in json.loads(mainfile.read_text())['jobs'])
    completed=[]
    for root in roots:
        for folder in sorted((root/'runs').glob('*')):
            manifest=folder/'manifest.json'
            if manifest.exists() and json.loads(manifest.read_text()).get('status')=='complete':completed.append(folder)
    if completed:report(completed,ROOT/'reports/public-study-v1/comparison',overwrite=True)
    state['status']='complete' if all(j.get('status')=='complete' for j in state['jobs']) else 'finished_with_pending_or_failed_jobs';save()
if __name__=='__main__':main()
