"""C-MTEB's separately released DuRetrieval variant (not full DuReader)."""
from collections import defaultdict
from .public import export


def import_duretrieval(root,output,*,qrels_root):
    try:import pyarrow.parquet as pq
    except ImportError as error:raise RuntimeError('Install Parquet support: pip install -e ".[datasets]"') from error
    corpus=sorted((root/'data').glob('corpus-*.parquet'));queries=sorted((root/'data').glob('queries-*.parquet'))
    labels=sorted((qrels_root/'data').glob('*.parquet'))
    if not corpus or not queries or not labels:raise ValueError('Missing corpus, query or qrels Parquet files')
    documents=[];questions=[];relevant=defaultdict(list)
    for path in corpus:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            for row in batch.to_pylist():documents.append({'id':str(row['id']),'text':row['text'],'metadata':{'unit':'released_passage','release':'C-MTEB/DuRetrieval'}})
    declared=sum(pq.ParquetFile(path).metadata.num_rows for path in corpus)
    if len(documents)!=declared:raise ValueError(f'Incomplete C-MTEB corpus: {len(documents)}/{declared}')
    for path in labels:
        for row in pq.read_table(path).to_pylist():
            if row['score']>0:relevant[str(row['qid'])].append(str(row['pid']))
    for path in queries:
        for row in pq.read_table(path).to_pylist():
            qid=str(row['id'])
            if not relevant.get(qid):raise ValueError(f'No relevance labels for {qid}')
            questions.append({'id':qid,'text':row['text'],'language':'zh','answers':[],
                              'relevant_doc_ids':sorted(set(relevant[qid])), 'metadata':{'split':'C-MTEB-dev','answer_kind':'retrieval_only'}})
    result=export('duretrieval-cmteb',root,output,documents,questions,[*corpus,*queries],
        [f'Complete C-MTEB released corpus: {len(documents)} passages; no further corpus subsampling.',
         'Distinct named benchmark variant; not the original 8.09-million-passage DuReader-Retrieval benchmark.',
         'Native passage relevance labels only; answer/span metrics remain null.',
         'Qrels source is separate: '+str(qrels_root.resolve())])
    # The qrels lie outside root: store their hashes without pretending they share its path namespace.
    from ..io import digest,write_json
    result['qrels_sha256']={str(path.resolve()):digest(path) for path in labels}
    write_json(output/'import_manifest.json',result)
    return result
