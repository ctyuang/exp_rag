#!/usr/bin/env python3
"""Process approved PDF adaptations as archives arrive; keep official visual task separate."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from raglab.datasets.finrag_text import import_finrag_text
from raglab.config import dumps_toml
from raglab.io import write_json,digest
from scripts.prepare_public_study import extracted,suite


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--timeout-hours',type=float,default=48);args=parser.parse_args()
    os.chdir(ROOT);statefile=ROOT/'outputs/public-study-v1/finrag-text-preparation.json';start=time.monotonic()
    state={'status':'waiting_for_pdf_archives','official_visual_benchmark':'pending','languages':{}}
    plan=json.loads((ROOT/'outputs/data-preparation/finragbench-download-plan.json').read_text())
    expected={f['path']:f['size'] for f in plan['files']}
    raw=ROOT/'data/raw/finragbench-v'
    while time.monotonic()-start<args.timeout_hours*3600:
        for language,suffix,encoder,profile in [('zh','ch','e5-small-cpu-study','cpu-study-zh-v1'),('en','en','bge-small-en-cpu-study','cpu-study-en-v1')]:
            corpus=f'finrag-text-{language}';output=ROOT/f'data/processed/{corpus}/v1'
            if output.exists():state['languages'][language]='ready'
            else:
                if state['languages'].get(language)=='failed':continue
                archive=raw/'pdfs_for_QA'/f'pdf_{suffix}.tar.gz'
                relative=str(archive.relative_to(raw))
                if not archive.exists() or archive.stat().st_size!=expected[relative]:
                    state['languages'][language]='downloading';continue
                state['languages'][language]='extracting_and_importing';state['updated_at']=time.time();write_json(statefile,state)
                try:
                    target=raw/'pdf-text'/language
                    extracted(archive,target)
                    result=import_finrag_text(raw,output,pdfs=target,language=language,extraction_dir=ROOT/'artifacts/pdf-text')
                    result['source_hf_revision']=plan['sha'];result['source_archive']={'bytes':archive.stat().st_size,'sha256':digest(archive)}
                    write_json(output/'import_manifest.json',result);state['languages'][language]='ready'
                except Exception as error:
                    state['languages'][language]='failed';state[language+'_error']=f'{type(error).__name__}: {error}'
            if state['languages'][language]=='ready':
                config={'dataset':{'corpus':f'../../data/processed/{corpus}/v1/corpus.jsonl','queries':f'../../data/processed/{corpus}/v1/queries.jsonl','query_limit':50,'seed':42}}
                configfile=ROOT/f'configs/corpora/{corpus}.toml'
                if not configfile.exists():configfile.write_text(dumps_toml(config))
                if (ROOT/f'configs/encoders/{encoder}.toml').exists():suite(f'{corpus}-methods-v1',[corpus],encoder,profile)
        state['updated_at']=time.time();write_json(statefile,state)
        if all(state['languages'].get(lang) in ('ready','failed') for lang in ('zh','en')):
            state['status']='text_import_failed' if any(state['languages'][lang]=='failed' for lang in ('zh','en')) else 'text_adaptations_ready_official_visual_benchmark_pending'
            write_json(statefile,state);return
        time.sleep(30)
    state['status']='pending_downloads_or_import_failures';write_json(statefile,state)
if __name__=='__main__':main()
