"""Explicit text-only PDF adaptation of FinRAGBench-V's selected source PDFs."""
from __future__ import annotations
import csv
import re
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path
from .public import read,export
from ..io import digest,fingerprint,write_json


def import_finrag_text(root,output,*,pdfs,language,extraction_dir):
    import pymupdf
    suffix='ch' if language=='zh' else 'en'
    source=root/'queries'/f'queries_{suffix}.json';labels=root/'qrels'/f'qrels_{suffix}.tsv'
    relevant=defaultdict(list)
    with labels.open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if float(row['score'])>0:relevant[row['query-id']].append(row['corpus-id'])
    documents=[];issues=[];aliases=defaultdict(list);paths=sorted(p for p in pdfs.rglob('*') if p.is_file() and p.suffix.lower()=='.pdf')
    if not paths:raise ValueError(f'No source PDFs available in {pdfs}')
    extraction_dir.mkdir(parents=True,exist_ok=True)
    def normalized(name):return unicodedata.normalize('NFC',name).casefold()
    for index,path in enumerate(paths):
        doc_id=path.stem;key=digest(path);cache=extraction_dir/f'{key}-pymupdf-{pymupdf.VersionBind}.json'
        try:
            if cache.exists():pages=read(cache)['pages']
            else:
                with pymupdf.open(path) as document:pages=[page.get_text('text',sort=False) or '' for page in document]
                write_json(cache,{'source_sha256':key,'extractor':'pymupdf','version':pymupdf.VersionBind,'pages':pages})
            text='\n\n'.join(pages)
            if not text.strip():
                issues.append({'document':doc_id,'issue':'no_extractable_pdf_text','action':'not indexed; no OCR or invented source text'});continue
        except Exception as error:
            issues.append({'document':doc_id,'issue':'pdf_extraction_failed','error_type':type(error).__name__});continue
        if any(d['id']==doc_id for d in documents):raise ValueError(f'Ambiguous duplicate PDF filename: {doc_id}')
        documents.append({'id':doc_id,'text':text,'metadata':{'unit':'selected_source_pdf_text','language':language,'pages':len(pages)}})
        aliases[normalized(doc_id)].append(doc_id)
        if (index+1)%10==0:print(f'FinRAG text extraction {language}: {index+1}/{len(paths)} PDFs',flush=True)
    questions=[]
    records=read(source);counts=Counter(q['query-id'] for q in records);seen=set()
    for q in records:
        original_id=q['query-id'];key=fingerprint(q)
        if key in seen:
            issues.append({'query_id':original_id,'issue':'identical_duplicate_query_record','action':'deduplicated exact source record'})
            continue
        seen.add(key)
        collision=counts[original_id]>1
        query_id=f'{original_id}/variant-{key}' if collision else original_id
        if collision:
            issues.append({'query_id':query_id,'original_query_id':original_id,'issue':'native_query_id_collision',
                           'action':'preserve distinct question with deterministic content suffix and original qrels ID'})
        page_ids=sorted(set(relevant.get(q['query-id'],[])));gold=set();unmapped=[]
        for page_id in page_ids:
            match=re.fullmatch(r'(.+)_([0-9]+)\.png',page_id)
            candidates=aliases.get(normalized(match[1]),[]) if match else []
            if len(candidates)==1:gold.add(candidates[0])
            else:unmapped.append(page_id)
        if unmapped or not page_ids:
            issues.append({'query_id':q['query-id'],'issue':'gold_pdf_not_uniquely_available_as_text','page_ids':unmapped,
                           'action':'retain question; document/span scores null rather than use incomplete source labels'})
            gold=set()
        if collision and len(gold)>1:
            issues.append({'query_id':query_id,'issue':'ambiguous_native_query_id_document_labels',
                           'action':'qrels span multiple PDFs under reused ID; document metrics null'})
            gold=set()
        questions.append({'id':query_id,'text':q['query'],'language':language,'answers':[q['answer']],
                          'relevant_doc_ids':sorted(gold),'metadata':{'split':'public_pdf_text_adaptation','answer_kind':'financial_free_text',
                          'category':q['category'],'native_answer_type':q['answer_type'],'original_relevant_page_ids':page_ids,
                          'original_query_id':original_id,'native_id_collision':collision,
                          'source_mapping_complete':bool(gold),'page_number_base':'not verified; page/span scores disabled',
                          'visual_information_unavailable':True}})
    result=export(f'finragbench-v-text-only-{language}',root,output,documents,questions,[source,labels],
        ['User-approved text-only PDF adaptation. Not the official visual benchmark or its full distractor corpus.',
         'Search every extractable PDF in the released selected-for-QA archive, not just the pilot questions gold PDFs.',
         'Only PDF document relevance is scored. Native page IDs are preserved, but page numbering was not verified; no page or answer-span metrics are fabricated.',
         'Charts, image-only tables and scans may lose information; no claim that every visual question is answerable from text.',
         'No questions, reference answers, qrels or category annotations enter searchable source text.',
         'Source PDFs live under '+str(pdfs.resolve()),
         'Distinct native questions retained; exact duplicate records are deduplicated and logged.',
         'Native ID collisions receive deterministic content suffixes and retain original qrels IDs; ambiguous multi-PDF labels remain unscored.'],issues)
    result['source_pdf_sha256']={str(p.relative_to(pdfs)):digest(p) for p in paths}
    # Dataset revision is supplied separately by the preparation coordinator.
    write_json(output/'import_manifest.json',result)
    return result
