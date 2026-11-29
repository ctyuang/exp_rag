from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from raglab.benchmark import benchmark_encoder
from raglab.chunking import build_chunks, input_length, token_chunks
from raglab.data import Document, Evidence, Query
from raglab.encoders import SentenceTransformerEncoder
from raglab.metrics import evidence_metrics
from raglab.runner import read_config


ROOT = Path(__file__).resolve().parents[1]


class CharacterTokenizer:
    """Small deterministic tokenizer for offset/budget tests; no model downloads."""
    is_fast = True
    model_max_length = 512

    def __call__(self, text, add_special_tokens=True, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [self(item, add_special_tokens=add_special_tokens)["input_ids"] for item in text]}
        offsets = [(match.start(), match.end()) for match in re.finditer(r"\S", text)]
        ids = list(range(len(offsets)))
        if add_special_tokens:
            ids = [-1] + ids + [-2]
        return {"input_ids": ids, "offset_mapping": offsets}


class TokenChunkingTests(unittest.TestCase):
    def test_multilingual_offsets_prompt_budget_and_full_evidence_coverage(self):
        docs = [Document("a", "  Notice: cafe\u0301.\r\n员工申请年假需要经理批准。  ")]
        tokenizer = CharacterTokenizer()
        chunks = token_chunks(docs, tokenizer, size=16, overlap=3, prompt="passage: ")
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].start, 0)
        self.assertEqual(chunks[-1].end, len(docs[0].text))
        for chunk in chunks:
            self.assertEqual(chunk.text, docs[0].text[chunk.start:chunk.end])
            self.assertLessEqual(input_length(tokenizer, chunk.text, "passage: "), 16)
        query = Query("q", "q", evidence=(Evidence("a", 0, len(docs[0].text)),))
        self.assertEqual(evidence_metrics(query, chunks)["evidence_recall"], 1)

    def test_prompt_that_leaves_no_content_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            token_chunks([Document("a", "text")], CharacterTokenizer(), size=5, overlap=0, prompt="passage: ")

    def test_token_budget_cannot_exceed_encoder_limit(self):
        with patch("raglab.chunking.load_tokenizer", return_value=CharacterTokenizer()):
            with self.assertRaisesRegex(ValueError, "exceeds encoder input limit"):
                build_chunks([Document("a", "text")], {"mode": "tokens", "size_tokens": 600, "overlap_tokens": 10},
                             {"provider": "sentence_transformers", "max_seq_length": 512})

    def test_slow_tokenizer_is_rejected(self):
        tokenizer = CharacterTokenizer()
        tokenizer.is_fast = False
        with self.assertRaisesRegex(ValueError, "fast tokenizer"):
            token_chunks([Document("a", "text")], tokenizer, 16, 0)

    def test_actual_retokenization_growth_is_checked(self):
        class BoundaryTokenizer(CharacterTokenizer):
            def __call__(self, text, add_special_tokens=True, **kwargs):
                result = super().__call__(text, add_special_tokens=add_special_tokens, **kwargs)
                # Simulate a slice gaining extra tokens when separated from its document.
                if add_special_tokens and isinstance(text, str) and text:
                    result["input_ids"] += [99, 100]
                return result
        tokenizer = BoundaryTokenizer()
        doc = Document("a", "abcdefghijklmnop")
        chunks = token_chunks([doc], tokenizer, size=8, overlap=1)
        self.assertTrue(all(input_length(tokenizer, c.text) <= 8 for c in chunks))
        self.assertEqual(evidence_metrics(Query("q", "q", evidence=(Evidence("a", 0, len(doc.text)),)), chunks)["evidence_recall"], 1)


class EncoderLengthTests(unittest.TestCase):
    def make_model(self):
        model = MagicMock()
        model.device = "cpu"
        model.max_seq_length = 10
        model.get_sentence_embedding_dimension.return_value = 2
        model.parameters.return_value = []
        model.tokenizer = CharacterTokenizer()
        model.encode.return_value.tolist.return_value = [[1.0, 0.0]]
        return model

    def test_overlength_query_is_rejected_before_inference(self):
        model = self.make_model()
        module = SimpleNamespace(SentenceTransformer=MagicMock(return_value=model))
        with patch.dict("sys.modules", {"sentence_transformers": module}):
            encoder = SentenceTransformerEncoder({"model": "fixture", "query_prompt": "query: "})
            with self.assertRaisesRegex(ValueError, "query input 0 has .*tokens"):
                encoder.encode_queries(["question too long"])
        model.encode.assert_not_called()

    def test_safe_input_is_encoded_with_correct_prefix(self):
        model = self.make_model()
        model.max_seq_length = 12
        module = SimpleNamespace(SentenceTransformer=MagicMock(return_value=model))
        with patch.dict("sys.modules", {"sentence_transformers": module}):
            encoder = SentenceTransformerEncoder({"model": "fixture", "document_prompt": "passage: "})
            self.assertEqual(encoder.encode_documents(["a"]), [[1.0, 0.0]])
        self.assertEqual(model.encode.call_args.kwargs["prompt"], "passage: ")

    def test_config_cannot_extend_model_position_limit(self):
        model = self.make_model()
        module = SimpleNamespace(SentenceTransformer=MagicMock(return_value=model))
        with patch.dict("sys.modules", {"sentence_transformers": module}):
            with self.assertRaisesRegex(ValueError, "cannot exceed"):
                SentenceTransformerEncoder({"model": "fixture", "max_seq_length": 512})


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_is_bounded_and_never_calls_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"benchmark"
            with patch("raglab.generation.ChatGenerator.generate") as generate:
                report = benchmark_encoder(ROOT/"configs/demo.toml", output, 2)
                generate.assert_not_called()
            self.assertEqual(report["sample_chunks"], 2)
            self.assertEqual(report["corpus_chunks"], 6)
            self.assertGreater(report["chunks_per_second"], 0)
            self.assertEqual(report["status"], "complete")
            self.assertAlmostEqual(report["estimated_full_corpus_seconds"], report["encoding_seconds"]*3)
            self.assertEqual(json.loads((output/"benchmark.json").read_text())["status"], "complete")

    def test_bad_sample_size_and_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                benchmark_encoder(ROOT/"configs/demo.toml", Path(tmp)/"new", 0)
            with self.assertRaises(FileExistsError):
                benchmark_encoder(ROOT/"configs/demo.toml", Path(tmp), 1)

    def test_small_cpu_configs(self):
        english = read_config(ROOT/"configs/cpu-english.toml")
        multilingual = read_config(ROOT/"configs/cpu-multilingual.toml")
        self.assertEqual(english["encoder"]["model"], "BAAI/bge-small-en-v1.5")
        self.assertEqual(multilingual["encoder"]["query_prompt"], "query: ")
        for config in (english, multilingual):
            self.assertEqual(config["chunking"]["mode"], "tokens")
            self.assertEqual(config["encoder"]["device"], "cpu")
            self.assertFalse(config["generation"]["enabled"])
