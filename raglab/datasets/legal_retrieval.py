"""LeCaRDv2 import; explicit case-level relevance, without fabricated answer spans."""
from pathlib import Path
from .public import export, lines


def import_lecard(root, output, *, candidates):
    source=root/'query/test_query.json';labels=root/'label/test_relevence_gold.trec'
    rows=lines(source);relevant={}
    for line in labels.read_text().splitlines():
        qid,_,pid,score=line.split()
        if int(score)>=2:relevant.setdefault(qid,[]).append(pid)
    paths=sorted(candidates.rglob('*.json'))
    if not paths:raise ValueError(f'No candidate case JSON files found: {candidates}')
    documents=[];ids=set()
    import json
    for path in paths:
        record=json.loads(path.read_text(encoding='utf-8'))
        records=record if isinstance(record,list) else [record]
        for case in records:
            doc_id=str(case['pid']);text=case['qw']
            if doc_id in ids:raise ValueError(f'Duplicate candidate case ID: {doc_id}')
            ids.add(doc_id);documents.append({'id':doc_id,'text':text,'metadata':{'unit':'full_legal_case'}})
    if len(documents)!=55192:raise ValueError(f"Incomplete LeCaRDv2 candidate corpus: {len(documents)}/55192 cases")
    questions=[];issues=[]
    for q in rows:
        qid=str(q['id']);gold=sorted(set(relevant.get(qid,[])))
        if not gold:
            issues.append({'query_id':qid,'issue':'no_grade_2_or_higher_judgments','action':'excluded; not labeled unanswerable'});continue
        missing=set(gold)-ids
        if missing:raise ValueError(f'Candidate archive missing gold cases for query {qid}: {sorted(missing)[:5]}')
        questions.append({'id':qid,'text':q['query'],'language':'zh','answers':[],'relevant_doc_ids':gold,
                          'metadata':{'split':'official_test','answer_kind':'retrieval_only','relevance_threshold':2}})
    result=export('lecardv2',root,output,documents,questions,[source,labels],
        ['Official held-out test queries with relevance grades >=2; full declared candidate collection searched.',
         'Native case-to-case retrieval: no question-answer gold or exact evidence spans are supplied.',
         'Long query cases require explicit window-mean query encoding; no silent truncation.',
         'Candidate JSON source files are stored separately under '+str(candidates.resolve()),
         'Normalized corpus hash in this manifest fingerprints every imported candidate text.'],issues)

    archive=candidates.parent/'candidates.archive'
    if archive.exists():
        from ..io import digest,write_json
        result['candidate_archive']={'path':str(archive.resolve()),'sha256':digest(archive),'bytes':archive.stat().st_size}
        write_json(output/'import_manifest.json',result)
    return result
