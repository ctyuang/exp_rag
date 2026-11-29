"""Page relevance diagnostics, deliberately distinct from exact answer-span recall."""
from __future__ import annotations


def page_metrics(query, chunks):
    pages=query.metadata.get('page_evidence',[])
    if not pages:return {}
    fractions=[]
    for page in pages:
        start,end=page['start'],page['end']
        if end<start:raise ValueError("Invalid annotated page offsets")
        if end==start:
            fractions.append(0.0);continue
        intervals=sorted((max(start,c.start),min(end,c.end)) for c in chunks
                         if c.doc_id==page['doc_id'] and c.start<end and c.end>start)
        covered=0;last=start
        for a,b in intervals:
            covered+=max(0,b-max(last,a));last=max(last,b)
        fractions.append(covered/(end-start))
    if not fractions:return {}
    return {'page_hit_recall':sum(v>0 for v in fractions)/len(fractions),
            'all_pages_hit':float(all(v>0 for v in fractions)),
            'page_character_coverage':sum(fractions)/len(fractions)}
