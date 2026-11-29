#!/usr/bin/env python3
"""Finish verified imports and publish runnable suites as assets arrive."""
from __future__ import annotations
import argparse
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from raglab.config import dumps_toml,validate_config,load_config
from raglab.io import write_json
from raglab.datasets.crud import import_crud
from raglab.datasets.legal_retrieval import import_lecard
from raglab.datasets.parquet_retrieval import import_duretrieval


def extracted(archive,target):
    marker=target/'.complete'
    if marker.exists():return
    target.mkdir(parents=True,exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                destination=(target/member.filename).resolve()
                if not destination.is_relative_to(target.resolve()) or (member.external_attr>>16)&0o170000==0o120000:
                    raise ValueError('Unsafe candidate archive member')
                if member.is_dir():destination.mkdir(parents=True,exist_ok=True);continue
                destination.parent.mkdir(parents=True,exist_ok=True)
                with source.open(member) as incoming,destination.open('wb') as outgoing:shutil.copyfileobj(incoming,outgoing)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as source:source.extractall(target,filter='data')
    else:raise ValueError('Candidate download is not a recognized ZIP/TAR archive')
    marker.write_text('Archive extracted successfully\n')


def suite(name,corpora,encoder,profile):
    config={'suite':{'id':name,'profile':f'../profiles/{profile}.toml','corpora':[f'../corpora/{c}.toml' for c in corpora],
                     'encoders':[f'../encoders/{encoder}.toml'],'methods':[f'../methods/{m}.toml' for m in ('bm25','dense','hybrid')],'repetitions':1}}
    path=ROOT/f'configs/suites/{name}.toml'
    if not path.exists():path.write_text(dumps_toml(config))


def corpus_config(name):
    config={'dataset':{'corpus':f'../../data/processed/{name}/v1/corpus.jsonl','queries':f'../../data/processed/{name}/v1/queries.jsonl','query_limit':50,'seed':42}}
    path=ROOT/f'configs/corpora/{name}.toml'
    if not path.exists():path.write_text(dumps_toml(config))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--timeout-hours',type=float,default=12);args=parser.parse_args()
    os.chdir(ROOT);statepath=ROOT/'outputs/public-study-v1/preparation-state.json';statepath.parent.mkdir(parents=True,exist_ok=True)
    (statepath.parent/'preparation.pid').write_text(str(os.getpid())+'\n')
    state={'status':'running','datasets':{},'encoder':'downloading'};started=time.monotonic()
    def save():state['updated_at']=time.time();write_json(statepath,state)
    while time.monotonic()-started<args.timeout_hours*3600:
        ready=ROOT/'outputs/data-preparation/e5-snapshot-path.txt'
        if ready.exists() and state['encoder']!='ready':
            snapshot=Path(ready.read_text().strip())
            if not (snapshot/'model.safetensors').is_file():raise ValueError('Encoder ready marker has no weights')
            revision=snapshot.name;cache=str(snapshot.parents[2])
            encoder={'encoder':{'provider':'sentence_transformers','model':'intfloat/multilingual-e5-small','revision':revision,'cache_folder':cache,
                                'local_files_only':True,'device':'cpu','batch_size':16,'cpu_threads':2,'max_seq_length':512,'query_prompt':'query: ','document_prompt':'passage: '}}
            (ROOT/'configs/encoders/e5-small-cpu-study.toml').write_text(dumps_toml(encoder))
            tokenizer={k:v for k,v in encoder['encoder'].items() if k in ('provider','model','revision','cache_folder','local_files_only','max_seq_length','document_prompt')}
            profile={'include':['cpu-study-en-v1.toml'],'chunking':{'tokenizer':tokenizer}}
            (ROOT/'configs/profiles/cpu-study-zh-v1.toml').write_text(dumps_toml(profile))
            for name in ('cmrc2018','rgb'):corpus_config(name)
            suite('chinese-domains-v1',['cmrc2018','rgb'],'e5-small-cpu-study','cpu-study-zh-v1')
            state['encoder']='ready'
        # Download checks use expected names/sizes, not a partial directory's existence.
        inventory=ROOT/'outputs/data-preparation/crud-docs-inventory.json'
        crud_root=ROOT/'data/raw/crud-rag';out=ROOT/'data/processed/crud/v1'
        if out.exists():state['datasets']['crud']='ready'
        elif inventory.exists() and state['datasets'].get('crud')!='failed':
            expected=[row for row in json.loads(inventory.read_text()) if row['name'].startswith('documents_dup')]
            complete=all((crud_root/row['path']).is_file() and (crud_root/row['path']).stat().st_size==row['size'] for row in expected)
            if complete and (crud_root/'data/crud_split/split_merged.json').is_file():
                state['datasets']['crud']='importing';save()
                try:import_crud(crud_root,out);state['datasets']['crud']='ready'
                except Exception as error:state['datasets']['crud']='failed';state['crud_error']=f'{type(error).__name__}: {error}'
            else:state['datasets']['crud']='downloading'
        archive=ROOT/'data/raw/lecardv2/candidates.archive';out=ROOT/'data/processed/lecardv2/v1'
        if out.exists():state['datasets']['lecardv2']='ready'
        elif archive.exists() and state['datasets'].get('lecardv2')!='failed':
            state['datasets']['lecardv2']='extracting_and_importing';save()
            try:
                target=ROOT/'data/raw/lecardv2/extracted';extracted(archive,target)
                import_lecard(Path('/home/ctyuang/repos/LeCaRDv2'),out,candidates=target);state['datasets']['lecardv2']='ready'
            except Exception as error:state['datasets']['lecardv2']='failed';state['lecardv2_error']=f'{type(error).__name__}: {error}'
        else:state['datasets'].setdefault('lecardv2','downloading')
        out=ROOT/'data/processed/duretrieval-cmteb/v1'
        raw=ROOT/'data/raw/duretrieval-cmteb';labels=ROOT/'data/raw/duretrieval-cmteb-qrels'
        parquet=list((raw/'data').glob('corpus-*.parquet'))+list((raw/'data').glob('queries-*.parquet'))
        if out.exists():state['datasets']['duretrieval-cmteb']='ready'
        elif len(parquet)==2 and list((labels/'data').glob('*.parquet')) and state['datasets'].get('duretrieval-cmteb')!='failed':
            state['datasets']['duretrieval-cmteb']='importing';save()
            try:import_duretrieval(raw,out,qrels_root=labels);state['datasets']['duretrieval-cmteb']='ready'
            except ImportError:state['datasets']['duretrieval-cmteb']='waiting_for_parquet_dependency'
            except RuntimeError as error:
                state['datasets']['duretrieval-cmteb']='waiting_for_parquet_dependency' if 'Parquet support' in str(error) else 'failed'
                state['duretrieval_error']=str(error)
            except Exception as error:state['datasets']['duretrieval-cmteb']='failed';state['duretrieval_error']=f'{type(error).__name__}: {error}'
        else:state['datasets'].setdefault('duretrieval-cmteb','downloading')
        state['datasets']['dureader-full']='pending_external_registered_download; not substituted by C-MTEB variant'
        state['datasets']['finragbench-v']='annotations_ready; official_visual_corpus_pending'
        if state['encoder']=='ready':
            for name in ('crud','lecardv2','duretrieval-cmteb'):
                if state['datasets'].get(name)!='ready':continue
                corpus_config(name);encoder='e5-small-cpu-study'
                if name=='lecardv2':
                    settings=load_config(ROOT/'configs/encoders/e5-small-cpu-study.toml')
                    settings['encoder']['query_chunking']={'size_tokens':256,'overlap_tokens':32}
                    encoder='e5-small-lecard-query-windows'
                    (ROOT/f'configs/encoders/{encoder}.toml').write_text(dumps_toml(settings))
                suite(f'{name}-methods-v1',[name],encoder,'cpu-study-zh-v1')
        save()
        if state['encoder']=='ready' and all(state['datasets'].get(n) in ('ready','failed') for n in ('crud','lecardv2','duretrieval-cmteb')):
            state['status']='ready_with_explicit_visual_and_original_dureader_exclusions';save();return
        time.sleep(15)
    state['status']='preparation_timeout_with_pending_downloads';save()

if __name__=='__main__':main()
