"""Versioned adapters for released QA corpora; annotations never enter source text."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from .schema import load_dataset
from ..io import digest, write_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def span(doc_id, start, end):
    return {'doc_id': doc_id, 'start': start, 'end': end}


def unique(items):
    return list({json.dumps(item, sort_keys=True, ensure_ascii=False): item for item in items}.values())


def export(name, root, output, documents, questions, sources, notes, issues=None):
    if output.exists():
        raise FileExistsError(f'Dataset already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temporary:
        staging = Path(temporary)
        for filename, records in [('corpus.jsonl', documents), ('queries.jsonl', questions)]:
            with (staging/filename).open('w', encoding='utf-8') as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
        load_dataset(staging/'corpus.jsonl', staging/'queries.jsonl')
        commit = subprocess.run(['git','-C',str(root),'rev-parse','HEAD'], capture_output=True, text=True).stdout.strip()
        manifest = {'dataset': name, 'documents': len(documents), 'queries': len(questions),
                    'source_root': str(root.resolve()), 'source_commit': commit,
                    'source_sha256': {str(p.relative_to(root)): digest(p) for p in sources},
                    'corpus_sha256': digest(staging/'corpus.jsonl'), 'queries_sha256': digest(staging/'queries.jsonl'),
                    'notes': notes, 'issues': issues or []}
        write_json(staging/'import_manifest.json', manifest)
        staging.rename(output)
    return manifest


def import_policyqa(root, output, *, split='test', language='en', cmrc=False):
    documents, questions, sources = [], [], []
    issues = []
    for current in ('train','dev','test'):
        filename = (root/'squad-style-data'/f'cmrc2018_{current}.json') if cmrc else root/'data'/f'{current}.json'
        if not filename.exists():
            if current == split:
                raise FileNotFoundError(filename)
            continue
        sources.append(filename)
        for index, record in enumerate(read(filename)['data']):
            identity = record.get('id', record.get('title',str(index))) if cmrc else record.get('title',str(index))
            doc_id = f'{current}/{identity}'
            # Some QA releases repeat titles. Keep record identity, never conflate offsets.
            if any(d['id'] == doc_id for d in documents):
                doc_id += f'/{index}'
            parts=[];cursor=0
            for paragraph in sorted(record['paragraphs'], key=lambda p:p.get('index',0)):
                text=paragraph['context']; offset=cursor
                parts.append(text);cursor+=len(text)+2
                if current != split:
                    continue
                for q in paragraph['qas']:
                    answers=q.get('answers',[])
                    if not answers:
                        continue  # Unlabeled challenge items are not false unanswerables.
                    evidence=[]
                    for answer in answers:
                        start=answer['answer_start'];value=answer['text']
                        if start < 0 or not value or text[start:start+len(value)] != value:
                            if not cmrc:
                                raise ValueError(f"Source answer offset mismatch: {q['id']}")
                            if value and text.count(value)==1:
                                repaired=text.index(value)
                                issues.append({'query_id':q['id'],'issue':'answer_offset_repaired_by_unique_exact_match','old_start':start,'new_start':repaired})
                                start=repaired
                            else:
                                issues.append({'query_id':q['id'],'issue':'unmappable_answer_alternative','declared_start':start,
                                               'action':'preserve answer text; do not fabricate evidence'})
                                continue
                        evidence.append([span(doc_id, offset+start, offset+start+len(value))])
                    questions.append({'id':str(q['id']), 'text':q['question'], 'language':language,
                                      'answers':list(dict.fromkeys(a['text'] for a in answers)),
                                      'relevant_doc_ids':[doc_id], 'evidence_sets':unique(evidence),
                                      'metadata':{'split':current,'answer_kind':'alternatives'}})
            documents.append({'id':doc_id,'text':'\n\n'.join(parts),'metadata':{'split':current,'title':identity}})
    return export('cmrc2018' if cmrc else 'policyqa',root,output,documents,questions,sources,
        ['Full released context collection; questions from '+split+'.',
         'Document units are supplied source-context bundles, not verified complete original documents.',
         'Answer annotations are alternative sufficient evidence sets; annotations and summaries are not indexed.',
         'Unmappable answer alternatives remain reference text but carry no fabricated span; available alternatives are scored.'],issues)


def import_qmsum(root, output, *, split='test'):
    documents, questions, sources=[],[],[]
    for current in ('train','val','test'):
        for path in sorted((root/'data/ALL'/current).glob('*.json')):
            sources.append(path);record=read(path);doc_id=path.stem;parts=[];bounds=[];cursor=0
            for turn in record['meeting_transcripts']:
                text=f"{turn['speaker']}: {turn['content']}\n"
                bounds.append((cursor,cursor+len(text)));parts.append(text);cursor+=len(text)
            documents.append({'id':doc_id,'text':''.join(parts),'metadata':{'split':current}})
            if current != split:
                continue
            for index,q in enumerate(record['specific_query_list']):
                evidence=[]
                for a,b in q['relevant_text_span']:
                    a,b=int(a),int(b)
                    if not 0<=a<=b<len(bounds):
                        raise ValueError(f'Invalid transcript span: {path}')
                    evidence.append(span(doc_id,bounds[a][0],bounds[b][1]))
                questions.append({'id':f'{doc_id}/specific/{index}','text':q['query'],'language':'en','answers':[q['answer']],
                                  'relevant_doc_ids':[doc_id],'evidence':unique(evidence),
                                  'metadata':{'split':current,'answer_kind':'summary','annotation_granularity':'discussion_region'}})
    return export('qmsum',root,output,documents,questions,sources,
        ['All 232 released meetings searched together; only specific '+split+' queries evaluated.',
         'Turn ranges are inclusive in source, mapped to half-open character ranges including speaker labels.',
         'General summary queries excluded; broad discussion regions are not minimal answer facts.'])


def serialize_tatqa(record):
    parts=[];positions={};cursor=0
    def append(text):
        nonlocal cursor
        start=cursor;parts.append(text);cursor+=len(text);return start
    append('Table:\n')
    for row_index,row in enumerate(record['table']['table']):
        for col_index,cell in enumerate(row):
            if col_index:append(' | ')
            cell=str(cell);start=append(cell)
            positions[('table',row_index,col_index)]=(start,start+len(cell))
        append('\n')
    append('\n')
    for paragraph in sorted(record['paragraphs'],key=lambda p:p['order']):
        append(f"Paragraph {paragraph['order']}:\n")
        start=append(paragraph['text']);positions[('paragraph',str(paragraph['order']))]=(start,cursor)
        append('\n\n')
    return ''.join(parts),positions


def import_tatqa(root, output):
    documents=[];questions=[];issues=[]
    sources=[root/'dataset_raw'/f'tatqa_dataset_{split}.json' for split in ('train','dev','test_gold')]
    for path in sources:
        current=path.stem.removeprefix('tatqa_dataset_')
        for record in read(path):
            doc_id=f"{current}/{record['table']['uid']}";text,positions=serialize_tatqa(record)
            documents.append({'id':doc_id,'text':text,'metadata':{'split':current,'unit':'table_and_paragraph_bundle'}})
            if current!='test_gold':continue
            for q in record['questions']:
                evidence=[]
                for mapping in q.get('mappings',[]):
                    for key,coords in mapping.items():
                        if key=='table':
                            a,b=positions[('table',*coords)]
                        elif key.startswith('paragraph_'):
                            base,end=positions[('paragraph',key.split('_')[1])];start,stop=coords
                            if not 0<=start<stop<=end-base:
                                raise ValueError(f"Invalid TAT-QA offsets: {q['uid']}")
                            a,b=base+start,base+stop
                        else:raise ValueError(f'Unknown TAT-QA mapping: {key}')
                        if b>a:evidence.append(span(doc_id,a,b))
                if not evidence:issues.append({'query_id':q['uid'],'issue':'no_evidence_mapping','action':'document recall only; span scores null'})
                if len(q.get('facts',[]))!=len(q.get('mappings',[])):
                    issues.append({'query_id':q['uid'],'issue':'fact_mapping_count_mismatch','action':'use coordinates without zipped string assumptions'})
                value=q['answer'];answers=[str(v) for v in value] if isinstance(value,list) else [str(value)]
                questions.append({'id':q['uid'],'text':q['question'],'language':'en','answers':answers,'relevant_doc_ids':[doc_id],
                                  'evidence':unique(evidence),'metadata':{'split':current,'answer_kind':q['answer_type'],
                                  'scale':q.get('scale',''),'gold_answer':value,'official_evaluator':'TAT-QA',
                                  'answer_components_jointly_required':isinstance(value,list) and len(value)>1}})
    return export('tatqa',root,output,documents,questions,sources,
        ['Source collection comprises released train/dev/revised-test-gold context bundles; not complete report PDFs.',
         'Revised test-gold IDs are used directly; the unlabeled old test release is excluded.',
         'Raw tables serialized row by row with all cells and surrounding paragraphs; no QA or derivation leakage.',
         'Evidence maps only supplied cells/spans and is not asserted to be exhaustive semantic support.',
         'Generation requires official scale/numeric/multispan scoring; generic alternative-reference EM/F1 is not valid.'],issues)


def match_normalized(text, evidence):
    """Return source offsets under Unicode compatibility/whitespace normalization; never fuzzy-match."""
    if evidence in text:
        start=text.index(evidence);return start,start+len(evidence),'exact'
    def normalize(value,with_offsets=False):
        chars=[];offsets=[]
        for i,char in enumerate(value):
            for normalized in unicodedata.normalize('NFKC',char):
                if not normalized.isspace() and normalized not in '\u00ad\u200b\ufeff':
                    chars.append(normalized);offsets.append(i)
        return ''.join(chars),offsets
    normal,offsets=normalize(text);target,_=normalize(evidence)
    start=normal.find(target)
    if target and start>=0:return offsets[start],offsets[start+len(target)-1]+1,'unicode_whitespace'
    return None


def import_financebench(root, output, *, extraction_dir):
    try:
        import pymupdf
    except ImportError as error:
        raise RuntimeError('Install fast PDF support: pip install -e ".[pdf]"') from error
    sources=[root/'data/financebench_open_source.jsonl',root/'data/financebench_document_information.jsonl']
    records=lines(sources[0]);documents=[];questions=[];issues=[];pages_by_id={}
    extraction_dir.mkdir(parents=True,exist_ok=True)
    for index,path in enumerate(sorted((root/'pdfs').glob('*.pdf'))):
        sources.append(path);key=digest(path);cache=extraction_dir/f'{key}-pymupdf-{pymupdf.VersionBind}.json'
        with path.open('rb') as source_stream:
            source_stream.seek(max(0,path.stat().st_size-2048))
            if b'%%EOF' not in source_stream.read():
                issues.append({'document':path.stem,'issue':'missing_pdf_end_marker','action':'quarantined from corpus; gold-document check remains strict'})
                continue
        if cache.exists():pages=read(cache)['pages']
        else:
            try:
                with pymupdf.open(path) as reader:
                    pages=[page.get_text('text',sort=False) or '' for page in reader]
                write_json(cache,{'source_sha256':key,'extractor':'pymupdf','version':pymupdf.VersionBind,'pages':pages})
            except Exception as error:
                issues.append({'document':path.stem,'issue':'pdf_extraction_failed','type':type(error).__name__});continue
        parts=[];bounds=[];cursor=0
        for page in pages:
            bounds.append((cursor,cursor+len(page)));parts.append(page);cursor+=len(page)+2
        text='\n\n'.join(parts)
        if not text.strip():issues.append({'document':path.stem,'issue':'empty_extracted_document'});continue
        pages_by_id[path.stem]=(pages,bounds)
        documents.append({'id':path.stem,'text':text,'metadata':{'unit':'full_filing','pages':len(pages)}})
        if (index+1)%10==0:print(f'PDF extraction: {index+1} files checked; {len(documents)} documents available',flush=True)
    for q in records:
        doc_id=q['doc_name']
        if doc_id not in pages_by_id:raise ValueError(f"Gold PDF unavailable after extraction: {doc_id}")
        evidence=[];unmatched=[];page_evidence=[]
        for e in q['evidence']:
            pages,bounds=pages_by_id[e['doc_name']];page_num=e['evidence_page_num']
            if not 0<=page_num<len(pages):raise ValueError(f"Gold page out of bounds: {q['financebench_id']}")
            page_start,page_end=bounds[page_num]
            page_evidence.append(span(e['doc_name'],page_start,page_end))
            match=match_normalized(pages[page_num],e['evidence_text'])
            if match is None:
                unmatched.append({'page':page_num,'document':e['doc_name']});continue
            start,end,mode=match;offset=bounds[page_num][0]
            evidence.append(span(e['doc_name'],offset+start,offset+end))
        if unmatched:
            issues.append({'query_id':q['financebench_id'],'issue':'evidence_alignment_incomplete','unmatched':unmatched,
                           'action':'retain query/document labels; all span scores null to avoid partial-gold inflation'})
            evidence=[]
        questions.append({'id':q['financebench_id'],'text':q['question'],'language':'en','answers':[q['answer']],
                          'relevant_doc_ids':sorted({e['doc_name'] for e in q['evidence']}),'evidence':unique(evidence),
                          'metadata':{'split':'public_sample','answer_kind':'financial_free_text','evidence_alignment_complete':not unmatched,
                                      'page_evidence':unique(page_evidence)}})
    return export('financebench',root,output,documents,questions,sources,
        ['All parseable full PDFs searched, including distractor filings; not just question gold documents/pages.',
         'Evidence matching is exact or Unicode/whitespace-normalized within its annotated page; never guessed.',
         'Queries with any unmapped evidence keep document/page metrics but have null exact-span metrics.',
         'Page-hit metrics are coarser relevance diagnostics and must not be interpreted as answer-evidence recovery.',
         'PDF extraction is cached by file hash; source files remain unchanged.'],issues)


def import_rgb(root, output):
    source=root/'data/zh_refine.json'
    try:records=read(source)
    except json.JSONDecodeError:records=lines(source)
    if isinstance(records,dict):records=[records]
    documents={};questions=[]
    def add(text):
        doc_id=hashlib.sha256(text.encode()).hexdigest()
        documents.setdefault(doc_id,{'id':doc_id,'text':text,'metadata':{'unit':'released_web_passage'}})
        return doc_id
    for record in records:
        if any(not isinstance(p,str) for p in record['positive']+record['negative']):
            raise ValueError('RGB refined release must contain flat passage lists')
        positives=[add(text) for text in record['positive']]
        for text in record['negative']:add(text)
        answers=record['answer']
        if isinstance(answers,str):answers=[answers]
        components=[a if isinstance(a,list) else [a] for a in answers]
        if any(not isinstance(a,str) for group in components for a in group):
            raise ValueError('Unsupported RGB answer annotation')
        references=components[0] if len(components)==1 else [' ; '.join(group[0] for group in components)]
        questions.append({'id':f"zh_refine/{record['id']}",'text':record['query'],'language':'zh','answers':references,
                          'relevant_doc_ids':list(dict.fromkeys(positives)),
                          'metadata':{'split':'refined_public_sample','answer_kind':'rgb_components','answer_components':components,
                                      'official_evaluator':'RGB','native_task':'provided_context_robustness'}})
    return export('rgb-zh-refine-retrieval-adaptation',root,output,list(documents.values()),questions,[source],
        ['Retrieval adaptation: deduplicated union of every supplied positive and negative passage, searched globally.',
         'Passage relevance labels retained; no exact evidence spans are supplied or fabricated.',
         'This is not the original provided-context noise/counterfactual experiment. zh_int and zh_fact require separate protocols.',
         'Source license is CC BY-NC-SA 4.0; inspect upstream terms for intended use.'])
