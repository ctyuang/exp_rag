import json
import tempfile
import unittest
from pathlib import Path
from raglab.data import Chunk, Evidence, Query, load_dataset
from raglab.metrics import evidence_metrics
from raglab.datasets.public import import_policyqa, import_qmsum, import_tatqa, match_normalized
from raglab.stores.exact import ExactStore
from raglab.stores.numpy_exact import NumpyExactStore


class PublicCorporaTests(unittest.TestCase):
    def test_alternative_evidence_keeps_required_default(self):
        chunk=Chunk('c','d','abc',0,3)
        alternatives=Query('q','question',evidence_sets=((Evidence('d',0,3),),(Evidence('d',4,7),)))
        required=Query('q','question',evidence=(Evidence('d',0,3),Evidence('d',4,7)))
        self.assertEqual(evidence_metrics(alternatives,[chunk])['all_evidence'],1)
        self.assertEqual(evidence_metrics(required,[chunk])['all_evidence'],0)
        self.assertEqual(evidence_metrics(required,[chunk])['evidence_recall'],.5)
        conjunction=Query('q','question',evidence_sets=((Evidence('d',0,3),Evidence('d',4,7)),(Evidence('d',8,9),)))
        self.assertEqual(evidence_metrics(conjunction,[chunk])['all_evidence'],0)

    def test_policy_offsets_and_annotation_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data').mkdir()
            source={'data':[{'title':'policy','paragraphs':[{'index':2,'context':'earlier','summary':['LEAK'] , 'qas':[]},
                {'index':7,'context':'answer words','qas':[{'id':'q','question':'which','answers':[{'text':'answer','answer_start':0},{'text':'answer words','answer_start':0}]}]}]}]}
            (root/'data/test.json').write_text(json.dumps(source))
            result=import_policyqa(root,root/'normalized')
            docs,queries=load_dataset(root/'normalized/corpus.jsonl',root/'normalized/queries.jsonl')
            self.assertEqual(result['queries'],1)
            self.assertNotIn('LEAK',docs[0].text)
            self.assertEqual(len(queries[0].evidence_sets),2)
            evidence=queries[0].evidence_sets[0][0]
            self.assertEqual(docs[0].text[evidence.start:evidence.end],'answer')
            with self.assertRaises(FileExistsError):import_policyqa(root,root/'normalized')

    def test_qmsum_inclusive_turns_and_no_duplicate_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data/ALL/test').mkdir(parents=True)
            source={'meeting_transcripts':[{'speaker':'A','content':'first'},{'speaker':'B','content':'last'}],
                    'specific_query_list':[{'query':'which','answer':'both','relevant_text_span':[['0','1']]}],
                    'general_query_list':[{'query':'all','answer':'summary'}]}
            (root/'data/ALL/test/m.json').write_text(json.dumps(source))
            import_qmsum(root,root/'normalized')
            docs,queries=load_dataset(root/'normalized/corpus.jsonl',root/'normalized/queries.jsonl')
            self.assertEqual(len(queries),1)
            self.assertEqual(queries[0].evidence[0].end,len(docs[0].text))
            self.assertIn('B: last',docs[0].text)

    def test_tatqa_cell_and_paragraph_offsets_no_gold_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'dataset_raw').mkdir()
            record={'table':{'uid':'t','table':[['year','amount'],['2020','123']]},'paragraphs':[{'order':1,'text':'alpha beta'}],
                    'questions':[{'uid':'q','question':'which','answer':['123','beta'],'answer_type':'multi-span','scale':'million',
                                  'facts':['GOLD_LEAK','beta'],'mappings':[{'table':[1,1]},{'paragraph_1':[6,10]}]}]}
            for split in ('train','dev','test_gold'):
                (root/'dataset_raw'/f'tatqa_dataset_{split}.json').write_text(json.dumps([record]))
            import_tatqa(root,root/'normalized')
            docs,queries=load_dataset(root/'normalized/corpus.jsonl',root/'normalized/queries.jsonl')
            doc=next(d for d in docs if d.id==queries[0].relevant_doc_ids[0])
            self.assertEqual([doc.text[e.start:e.end] for e in queries[0].evidence],['123','beta'])
            self.assertNotIn('GOLD_LEAK',doc.text)
            self.assertTrue(queries[0].metadata['answer_components_jointly_required'])

    def test_cmrc_unknown_offsets_are_not_fabricated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'squad-style-data').mkdir()
            record={'data':[{'id':'d','title':'title','paragraphs':[{'context':'known source','qas':[
                {'id':'q','question':'what','answers':[{'text':'known','answer_start':0},{'text':'absent','answer_start':-1}]}]}]}]}
            (root/'squad-style-data/cmrc2018_dev.json').write_text(json.dumps(record))
            result=import_policyqa(root,root/'normalized',split='dev',language='zh',cmrc=True)
            _,queries=load_dataset(root/'normalized/corpus.jsonl',root/'normalized/queries.jsonl')
            self.assertEqual(queries[0].answers,('known','absent'))
            self.assertEqual(len(queries[0].evidence_sets),1)
            self.assertEqual(len(result['issues']),1)

    def test_financial_unmapped_span_retains_page_labels_without_fabrication(self):
        try:import pymupdf
        except ImportError:self.skipTest('Optional PDF dependency')
        from raglab.datasets.public import import_financebench
        from raglab.evaluation.pages import page_metrics
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'pdfs').mkdir();(root/'data').mkdir()
            document=pymupdf.open();page=document.new_page();page.insert_text((72,72),'source alpha beta')
            document.save(root/'pdfs/doc.pdf');document.close()
            q={'financebench_id':'q','doc_name':'doc','question':'what','answer':'alpha','evidence':[
                {'doc_name':'doc','evidence_page_num':0,'evidence_text':'not in extracted page','evidence_text_full_page':'not in extracted page'}]}
            (root/'data/financebench_open_source.jsonl').write_text(json.dumps(q)+'\n')
            (root/'data/financebench_document_information.jsonl').write_text('{}\n')
            result=import_financebench(root,root/'normalized',extraction_dir=root/'extracted')
            docs,questions=load_dataset(root/'normalized/corpus.jsonl',root/'normalized/queries.jsonl')
            self.assertFalse(questions[0].evidence)
            self.assertFalse(questions[0].metadata['evidence_alignment_complete'])
            self.assertIsNone(evidence_metrics(questions[0],[])['evidence_recall'])
            chunk=Chunk('c','doc',docs[0].text[:6],0,6)
            metrics=page_metrics(questions[0],[chunk])
            self.assertEqual(metrics['page_hit_recall'],1)
            self.assertLess(metrics['page_character_coverage'],1)
            self.assertEqual(len(result['issues']),1)

    def test_rgb_passage_labels_do_not_become_answer_evidence(self):
        from raglab.datasets.public import import_rgb
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data').mkdir()
            record={'id':1,'query':'question','positive':['source one','source two'],
                    'negative':['distractor'], 'answer':[['alias one','alias two'],'second component']}
            (root/'data/zh_refine.json').write_text(json.dumps(record)+'\n')
            import_rgb(root,root/'normalized')
            docs,questions=load_dataset(root/'normalized/corpus.jsonl',root/'normalized/queries.jsonl')
            self.assertEqual(len(docs),3)
            self.assertFalse(questions[0].evidence)
            self.assertEqual(questions[0].metadata['answer_components'],[['alias one','alias two'],['second component']])
            self.assertIsNone(evidence_metrics(questions[0],[])['evidence_recall'])

    def test_normalized_pdf_alignment_preserves_original_offsets(self):
        text='header\nＡ  B\nC tail'
        a,b,mode=match_normalized(text,'A B C')
        self.assertEqual(text[a:b],'Ａ  B\nC')
        self.assertIsNone(match_normalized(text,'A D C'))

    def test_vectorized_cosine_matches_reference_with_filtering_and_ties(self):
        try:import numpy
        except ImportError:self.skipTest('NumPy optional')
        chunks=[Chunk(str(i),'allowed' if i<4 else 'denied','text',0,4) for i in range(5)]
        vectors=[[1.,2.],[1.,2.],[-1.,-2.],[0.,0.],[2.,3.]]
        expected=ExactStore(chunks,vectors).search([2.,1.],{'allowed'},5)
        actual=NumpyExactStore(chunks,vectors).search([2.,1.],{'allowed'},5)
        self.assertEqual([h.chunk.id for h in actual],[h.chunk.id for h in expected])
        for a,b in zip(actual,expected):self.assertAlmostEqual(a.score,b.score,places=12)


class LongQueryTests(unittest.TestCase):
    def test_long_query_windows_keep_last_evidence_and_normalize_pool(self):
        from raglab.encoders.query_windows import encode_query
        from types import SimpleNamespace
        import math
        class Tokenizer:
            is_fast=True
            def __call__(self,text,add_special_tokens=True,**kwargs):
                result={'input_ids':list(range(len(text)+(2 if add_special_tokens else 0)))}
                if kwargs.get('return_offsets_mapping'):result['offset_mapping']=[(i,i+1) for i in range(len(text))]
                return result
        class Encoder:
            model=SimpleNamespace(tokenizer=Tokenizer())
            def encode_queries(self,texts):
                self.inputs=texts
                return [[float('Z' in text),1.] for text in texts]
        encoder=Encoder();text='a'*40+'Z'
        result=encode_query(encoder,text,{'query_prompt':'q:','query_chunking':{'size_tokens':16,'overlap_tokens':2}})
        self.assertIn('Z',encoder.inputs[-1])
        self.assertGreater(result[0],0)
        self.assertAlmostEqual(math.sqrt(sum(x*x for x in result)),1.)
        self.assertTrue(all(len(chunk)+4<=16 for chunk in encoder.inputs))


class FinragTextTests(unittest.TestCase):
    def test_text_adaptation_preserves_page_ids_without_guessing_page_base(self):
        try:import pymupdf
        except ImportError:self.skipTest('Optional PDF dependency')
        from raglab.datasets.finrag_text import import_finrag_text
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('queries','qrels','pdfs'):(root/folder).mkdir()
            doc=pymupdf.open();page=doc.new_page();page.insert_text((72,72),'Revenue was 123 million.');doc.save(root/'pdfs/report.pdf');doc.close()
            records=[{'query-id':'q','query':'Revenue?','answer':'123','category':'Text Inference','answer_type':'short'}]
            (root/'queries/queries_ch.json').write_text(json.dumps(records))
            (root/'qrels/qrels_ch.tsv').write_text('query-id\tcorpus-id\tscore\nq\treport_0.png\t1\n')
            result=import_finrag_text(root,root/'normalized',pdfs=root/'pdfs',language='zh',extraction_dir=root/'cache')
            docs,questions=load_dataset(root/'normalized/corpus.jsonl',root/'normalized/queries.jsonl')
            self.assertEqual(questions[0].relevant_doc_ids,('report',))
            self.assertFalse(questions[0].evidence)
            self.assertEqual(questions[0].metadata['original_relevant_page_ids'],['report_0.png'])
            self.assertNotIn('Revenue?',docs[0].text)
            self.assertEqual(result['documents'],1)


class FinragDuplicateIdTests(unittest.TestCase):
    def test_distinct_questions_sharing_native_id_keep_stable_unique_ids(self):
        try:import pymupdf
        except ImportError:self.skipTest('Optional PDF dependency')
        from raglab.datasets.finrag_text import import_finrag_text
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('queries','qrels','pdfs'):(root/folder).mkdir()
            doc=pymupdf.open();page=doc.new_page();page.insert_text((72,72),'Revenue 123. Costs 45.');doc.save(root/'pdfs/report.pdf');doc.close()
            records=[{'query-id':'shared','query':question,'answer':answer,'category':'Text Inference','answer_type':'short'}
                     for question,answer in [('Revenue?','123'),('Costs?','45')]]
            (root/'queries/queries_ch.json').write_text(json.dumps(records))
            (root/'qrels/qrels_ch.tsv').write_text('query-id\tcorpus-id\tscore\nshared\treport_0.png\t1\n')
            first=import_finrag_text(root,root/'first',pdfs=root/'pdfs',language='zh',extraction_dir=root/'cache')
            (root/'queries/queries_ch.json').write_text(json.dumps(records[::-1]))
            import_finrag_text(root,root/'second',pdfs=root/'pdfs',language='zh',extraction_dir=root/'cache')
            _,one=load_dataset(root/'first/corpus.jsonl',root/'first/queries.jsonl')
            _,two=load_dataset(root/'second/corpus.jsonl',root/'second/queries.jsonl')
            self.assertEqual(len(one),2)
            self.assertEqual(len({q.id for q in one}),2)
            self.assertEqual({q.text:q.id for q in one},{q.text:q.id for q in two})
            self.assertTrue(all(q.metadata['original_query_id']=='shared' for q in one))
            self.assertTrue(all(q.relevant_doc_ids==('report',) for q in one))
            self.assertEqual(sum(i['issue']=='native_query_id_collision' for i in first['issues']),2)
