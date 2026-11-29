"""CRUD QA retrieval adaptation with literal, auditable source-fragment mapping."""
from __future__ import annotations
import bisect
import hashlib
import json
import unicodedata
from pathlib import Path
from collections import defaultdict
from .public import export


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text) if not c.isspace())


def import_crud(root,output):
    source=root/'data/crud_split/split_merged.json'
    inventories=Path(__file__).resolve().parents[2]/'outputs/data-preparation/crud-docs-inventory.json'
    paths=sorted((root/'data/80000_docs').glob('documents_dup_part_*'))
    paths=[p for p in paths if not p.name.endswith('.partial')]
    if len(paths)!=45:raise ValueError(f'CRUD source collection incomplete: {len(paths)}/45 ordinary news parts')
    documents=[];by_id={};norms=[];prefixes=defaultdict(list);raw_lines=0
    for path in paths:
        with path.open(encoding='utf-8') as stream:
            for index,line in enumerate(stream,1):
                text=line.rstrip('\r\n')
                if not text.strip():continue
                raw_lines+=1;doc_id=hashlib.sha256(text.encode()).hexdigest()
                if doc_id in by_id:
                    documents[by_id[doc_id]]['metadata']['source_occurrences']+=1;continue
                by_id[doc_id]=len(documents)
                documents.append({'id':doc_id,'text':text,'metadata':{'unit':'released_news_fragment','source_file':path.name,'source_line':index,'source_occurrences':1}})
                value=normalized(text);norms.append(value)
                if len(value)>=64:prefixes[value[:64]].append(len(norms)-1)
    # Sentinel prevents matching a supplied news context across independent released fragments.
    combined='\0'.join(norms);starts=[];cursor=0
    for value in norms:starts.append(cursor);cursor+=len(value)+1
    mapping_cache={};questions=[];issues=[]
    def locate(news):
        value=normalized(news)
        if value in mapping_cache:return mapping_cache[value]
        indexes=set();pos=combined.find(value) if value else -1
        while pos>=0:
            indexes.add(bisect.bisect_right(starts,pos)-1);pos=combined.find(value,pos+1)
        if not indexes:
            # Some released sources are clipped fragments of the longer QA news context.
            # Accept only whole-fragment literal containment, not semantic/fuzzy similarity.
            candidates=set()
            for offset in range(max(0,len(value)-63)):
                candidates.update(prefixes.get(value[offset:offset+64],()))
            indexes={i for i in candidates if len(norms[i])>=128 and norms[i] in value}
        result=sorted(documents[i]['id'] for i in indexes);mapping_cache[value]=result;return result
    data=json.loads(source.read_text(encoding='utf-8'))
    for task in ('questanswer_1doc','questanswer_2docs','questanswer_3docs'):
        for index,q in enumerate(data[task]):
            refs=[q[key] for key in ('news1','news2','news3') if key in q]
            groups=[locate(news) for news in refs];complete=all(groups)
            identity=f"{task}/{q['ID']}/{index}"
            if not complete:issues.append({'query_id':identity,'issue':'source_reference_not_literally_mapped','mapped_sources':sum(bool(g) for g in groups),'expected_sources':len(groups),
                                            'action':'retain question; document/evidence metrics null rather than score incomplete gold'})
            gold=sorted({doc for group in groups for doc in group}) if complete else []
            questions.append({'id':identity,'text':q['questions'],'language':'zh','answers':[q['answers']], 'relevant_doc_ids':gold,
                              'metadata':{'split':'published_paper_subset','task':task,'answer_kind':'free_text','source_mapping_complete':complete,
                                          'source_fragment_groups':groups,'native_source_count':len(refs)}})
    return export('crud-qa-retrieval-adaptation',root,output,documents,questions,[source,*paths],
        ['Complete 45-part ordinary released news collection; '+str(raw_lines)+' nonblank source lines before exact deduplication.',
         'Released line fragments are source units, not asserted complete original news articles.',
         'Three artificial documents_hallu parts excluded from the normal QA corpus; correction tasks need separate protocols.',
         'Question sources map only by exact Unicode/whitespace-normalized containment, including entire source fragments clipped from longer QA contexts.',
         'No answer-support spans are supplied, so exact evidence metrics remain null. Source-fragment relevance is coarser than answer evidence.',
         'All source references must map before document metrics are enabled for a question; unknown sources are not labeled unanswerable.',
         'This runs QA retrieval, not all CRUD generation tasks or the original GPT-dependent RAGQuestEval metric.'],issues)
