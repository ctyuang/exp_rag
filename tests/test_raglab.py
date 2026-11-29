from __future__ import annotations

import json
import io
import tempfile
import unittest
import sys
import threading
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from raglab.adapters import import_legalbench, write_jsonl
from raglab.data import Chunk, Document, Evidence, Hit, Query, chunk_documents, eligible, load_dataset
from raglab.encoders import HashEncoder, SentenceTransformerEncoder, tokenize
from raglab.generation import ChatGenerator, pack_context
from raglab.metrics import answer_metrics, evidence_metrics
from raglab.retrieval import BM25, ExactStore, reciprocal_rank_fusion
from raglab.runner import read_config, run
from raglab.cli import main
from raglab.credentials import get_secret, read_env_file
from raglab.progress import Progress


ROOT = Path(__file__).resolve().parents[1]


class RetrievalTests(unittest.TestCase):
    def test_unicode_offsets_and_final_chunk(self):
        doc = Document("zh", "第一条：年假申请需要经理批准。")
        chunks = chunk_documents([doc], 8, 3)
        self.assertEqual(chunks[-1].end, len(doc.text))
        for chunk in chunks:
            self.assertEqual(chunk.text, doc.text[chunk.start:chunk.end])
        query = Query("q", "年假", evidence=(Evidence("zh", 0, len(doc.text)),))
        self.assertEqual(evidence_metrics(query, chunks)["evidence_recall"], 1)

    def test_document_hit_does_not_imply_evidence_recall(self):
        query = Query("q", "notice", evidence=(Evidence("a", 8, 12), Evidence("b", 0, 4)))
        chunks = [Chunk("a:0", "a", "wrong", 0, 5)]
        metrics = evidence_metrics(query, chunks)
        self.assertEqual(metrics["document_hit"], 1)
        self.assertEqual(metrics["document_recall"], 0.5)
        self.assertEqual(metrics["evidence_recall"], 0)
        self.assertEqual(metrics["all_evidence"], 0)

    def test_overlap_is_not_double_counted(self):
        query = Query("q", "q", evidence=(Evidence("a", 0, 10),))
        chunks = [Chunk("1", "a", "abcdef", 0, 6), Chunk("2", "a", "defgh", 3, 8)]
        self.assertAlmostEqual(evidence_metrics(query, chunks)["evidence_character_coverage"], 0.8)
        self.assertEqual(evidence_metrics(query, chunks)["evidence_recall"], 0)

    def test_unlabeled_and_unanswerable_are_not_zero_recall(self):
        for query in (Query("q", "q"), Query("q", "q", answerable=False)):
            self.assertTrue(all(value is None for value in evidence_metrics(query, []).values()))

    def test_context_truncation_changes_evidence_score(self):
        chunk = Chunk("source", "a", "0123456789", 0, 10)
        text, packed = pack_context([Hit(chunk, 1)], 14)
        self.assertLessEqual(len(text), 14)
        query = Query("q", "q", evidence=(Evidence("a", 7, 10),))
        self.assertEqual(evidence_metrics(query, [chunk])["evidence_recall"], 1)
        self.assertEqual(evidence_metrics(query, packed)["evidence_recall"], 0)
        self.assertEqual(packed[0].end, packed[0].start+len(packed[0].text))

    def test_context_includes_separators_in_budget(self):
        hits = [Hit(Chunk(str(i), "a", "abcdefghij", i*10, i*10+10), 1) for i in range(3)]
        text, _ = pack_context(hits, 27)
        self.assertLessEqual(len(text), 27)

    def test_permissions_filter_before_ranking(self):
        docs = [Document("public", "policy"), Document("secret", "salary", allowed_groups=("hr",))]
        chunks = chunk_documents(docs, 10, 0)
        vectors = [[0.0, 1.0], [1.0, 0.0]]
        query = Query("q", "salary")
        allowed = {d.id for d in docs if eligible(d, query)}
        store = ExactStore(chunks, vectors)
        self.assertEqual([h.chunk.doc_id for h in store.search([1.0, 0.0], allowed, 1)], ["public"])
        self.assertFalse(BM25(chunks).search("salary", allowed, 1))

    def test_metadata_scope(self):
        query = Query("q", "q", filters={"status": "executed"})
        self.assertFalse(eligible(Document("a", "text", {"status": "draft"}), query))
        self.assertFalse(eligible(Document("a", "text"), query))

    def test_bm25_handles_chinese(self):
        chunks = chunk_documents([Document("a", "年假需要经理批准"), Document("b", "设备采购")], 100, 0)
        self.assertEqual(BM25(chunks).search("年假", {"a", "b"}, 1)[0].chunk.doc_id, "a")
        self.assertEqual(tokenize("年假 PTO"), ["年", "假", "pto"])

    def test_rrf_rewards_agreement_without_duplicating_chunks(self):
        a, b = Chunk("a", "a", "a", 0, 1), Chunk("b", "b", "b", 0, 1)
        result = reciprocal_rank_fusion([[Hit(a, 1), Hit(b, 0)], [Hit(b, 10)]])
        self.assertEqual([h.chunk.id for h in result], ["b", "a"])

    def test_vectors_must_match_corpus(self):
        with self.assertRaises(ValueError):
            ExactStore([Chunk("a", "a", "a", 0, 1)], [])

    def test_hash_fixture_determinism(self):
        first, second = HashEncoder(), HashEncoder()
        self.assertEqual(first.encode_queries(["年假 notice"]), second.encode_documents(["年假 notice"]))

    def test_answer_aliases_and_absent_reference(self):
        self.assertEqual(answer_metrics("ＳＧＤ 8000", ("SGD 8000",))["answer_exact_match"], 1)
        self.assertIsNone(answer_metrics("answer", ())["answer_token_f1"])
        self.assertEqual(answer_metrics("经理批准", ("经理批准",))["answer_token_f1"], 1)


class DatasetTests(unittest.TestCase):
    def test_fixture_is_valid(self):
        docs, queries = load_dataset(ROOT/"examples/enterprise/corpus.jsonl", ROOT/"examples/enterprise/queries.jsonl")
        self.assertEqual(len(docs), 6)
        self.assertEqual(len(queries), 6)

    def test_reject_inaccessible_gold_and_out_of_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root/"corpus.jsonl", [{"id": "a", "text": "secret", "allowed_groups": ["hr"]}])
            for evidence in ([{"doc_id": "a", "start": 0, "end": 3}], [{"doc_id": "a", "start": 0, "end": 100}]):
                write_jsonl(root/"queries.jsonl", [{"id": "q", "text": "q", "evidence": evidence}])
                with self.assertRaises(ValueError):
                    load_dataset(root/"corpus.jsonl", root/"queries.jsonl")

    def test_legalbench_import_preserves_corpus_and_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"source/corpus").mkdir(parents=True)
            (root/"source/benchmarks").mkdir()
            text = "Terms\r\nNotice: 60 days."
            (root/"source/corpus/a.txt").write_bytes(text.encode())
            (root/"source/corpus/distractor.txt").write_text("Irrelevant contract", encoding="utf-8")
            benchmark = {"tests": [{"query": "Notice?", "snippets": [{"file_path": "a.txt", "span": [15, 22]}]}]}
            (root/"source/benchmarks/contracts.json").write_text(json.dumps(benchmark), encoding="utf-8")
            import_legalbench(root/"source", root/"normalized")
            docs, queries = load_dataset(root/"normalized/corpus.jsonl", root/"normalized/queries.jsonl")
            self.assertEqual(len(docs), 2)  # Never shrink corpus using gold query documents.
            self.assertEqual(docs[0].text, text)
            self.assertFalse(queries[0].answers)

    def test_legalbench_unicode_filename_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"source/corpus/cuad").mkdir(parents=True)
            (root/"source/benchmarks").mkdir()
            filename = "cuad/LECLANCH\u00c9.txt"
            reference = "cuad/LECLANCHE\u0301.txt"
            text = "Clause: cafe\u0301.\r\nNotice: 60 days."
            (root/"source/corpus"/filename).write_bytes(text.encode())
            benchmark = {"tests": [{"query": "Notice?", "snippets": [{"file_path": reference, "span": [23, 30]}]}]}
            (root/"source/benchmarks/cuad.json").write_text(json.dumps(benchmark))
            manifest = import_legalbench(root/"source", root/"normalized")
            docs, queries = load_dataset(root/"normalized/corpus.jsonl", root/"normalized/queries.jsonl")
            self.assertEqual(docs[0].text, text)
            self.assertEqual(queries[0].evidence[0], Evidence(filename, 23, 30))
            self.assertEqual(manifest["reference_path_aliases"], {reference: filename})

    def test_failed_import_does_not_publish_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"source/corpus").mkdir(parents=True)
            (root/"source/benchmarks").mkdir()
            (root/"source/corpus/a.txt").write_text("short")
            benchmark = {"tests": [{"query": "Notice?", "snippets": [{"file_path": "a.txt", "span": [0, 100]}]}]}
            (root/"source/benchmarks/test.json").write_text(json.dumps(benchmark))
            with self.assertRaisesRegex(ValueError, "Invalid evidence offsets"):
                import_legalbench(root/"source", root/"normalized")
            self.assertFalse((root/"normalized").exists())
            self.assertFalse(list(root.glob(".legalbench-import-*")))

    def test_ambiguous_unicode_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"source/corpus").mkdir(parents=True)
            (root/"source/benchmarks").mkdir()
            for name in ("\u00c5.txt", "\u212b.txt"):
                (root/"source/corpus"/name).write_text("contract")
            benchmark = {"tests": [{"query": "q", "snippets": [{"file_path": "A\u030a.txt", "span": [0, 3]}]}]}
            (root/"source/benchmarks/test.json").write_text(json.dumps(benchmark))
            with self.assertRaisesRegex(ValueError, "Ambiguous Unicode-equivalent"):
                import_legalbench(root/"source", root/"normalized")
            self.assertFalse((root/"normalized").exists())

    def test_import_does_not_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/"normalized"
            output.mkdir()
            marker = output/"keep.txt"
            marker.write_text("existing data")
            with self.assertRaises(FileExistsError):
                import_legalbench(root/"source", output)
            self.assertEqual(marker.read_text(), "existing data")


class RunTests(unittest.TestCase):
    def setUp(self):
        # Tests never read real repository credentials.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env_path = patch("raglab.credentials.REPO_ENV_PATH", Path(directory.name)/"absent.env")
        env_path.start()
        self.addCleanup(env_path.stop)

    def test_end_to_end_artifacts_and_permission_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"run"
            summary = run(ROOT/"configs/demo.toml", output)
            self.assertEqual(summary["records"], 18)
            manifest = json.loads((output/"manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertFalse(manifest["encoder"]["scientific_use"])
            rows = [json.loads(line) for line in (output/"predictions.jsonl").read_text().splitlines()]
            for row in rows:
                self.assertIsNone(row["response"])
                if row["query_id"] == "salary-unauthorized":
                    self.assertNotIn("payroll-private", {h["doc_id"] for h in row["retrieved"]})
                    self.assertIsNone(row["metrics"]["document_recall@1"])
            with self.assertRaises(FileExistsError):
                run(ROOT/"configs/demo.toml", output)

    def test_generation_http_adapter_receives_no_gold_answer(self):
        captured = []
        def transport(request, timeout):
            self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.method, "POST")
            captured.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": "60 days [source]"}}],
                                         "usage": {"total_tokens": 10}}).encode())

        with patch("raglab.generation.urllib.request.urlopen", side_effect=transport):
            generator = ChatGenerator({"model": "fixture", "base_url": "https://api.deepseek.com"})
            response = generator.generate("Notice period?", "[source]\n60 days")
            self.assertEqual(response["usage"]["total_tokens"], 10)
            self.assertEqual(captured[0]["messages"][-1]["content"], "Sources:\n[source]\n60 days\n\nQuestion:\nNotice period?")
            self.assertNotIn("evidence", captured[0])

    def test_failure_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"failed"
            with patch("raglab.runner.make_encoder", side_effect=RuntimeError("fixture failure")):
                with self.assertRaises(RuntimeError):
                    run(ROOT/"configs/demo.toml", output)
            self.assertEqual(json.loads((output/"manifest.json").read_text())["status"], "failed")

    def test_deepseek_request_authentication_and_thinking_mode(self):
        config = read_config(ROOT/"configs/deepseek.toml")["generation"]

        def transport(request, timeout):
            self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer test-only-placeholder")
            body = json.loads(request.data)
            self.assertEqual(body["thinking"], {"type": "disabled"})
            self.assertEqual(body["model"], "deepseek-flash")
            self.assertNotIn("test-only-placeholder", request.data.decode())
            return io.BytesIO(json.dumps({"model": "provider-model", "id": "request-id",
                                         "choices": [{"message": {"content": "Answer"}, "finish_reason": "stop"}],
                                         "usage": {"total_tokens": 30}}).encode())

        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-only-placeholder"}):
            with patch("raglab.generation.urllib.request.urlopen", side_effect=transport):
                response = ChatGenerator(config).generate("Question", "Source")
        self.assertEqual(response["model"], "provider-model")
        self.assertEqual(response["finish_reason"], "stop")
        self.assertNotIn("test-only-placeholder", json.dumps(response))

    def test_missing_hosted_key_fails_before_encoder_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {}, clear=True), patch("raglab.credentials.REPO_ENV_PATH", Path(tmp)/"absent.env"):
                with patch("raglab.runner.make_encoder") as encoder:
                    with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                        run(ROOT/"configs/deepseek.toml", Path(tmp)/"run")
                    encoder.assert_not_called()

    def test_config_rejects_non_boolean_thinking(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"config.toml"
            path.write_text((ROOT/"configs/demo.toml").read_text() + '\nthinking = "false"\n')
            with self.assertRaises(ValueError):
                read_config(path)

    def test_previous_local_config_now_uses_deepseek(self):
        self.assertEqual(read_config(ROOT/"configs/local.toml"), read_config(ROOT/"configs/deepseek.toml"))

    def test_cli_defaults_to_deepseek_config(self):
        with patch.object(sys, "argv", ["raglab", "run", "--output", "outputs/default-pilot"]):
            with patch("raglab.cli.run", return_value={"records": 1}) as execute:
                with patch("builtins.print"):
                    main()
        execute.assert_called_once_with(Path("configs/deepseek.toml"), Path("outputs/default-pilot"), debug=False)

    def test_debug_logs_stages_without_changing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run(ROOT/"configs/demo.toml", root/"quiet")
            messages = io.StringIO()
            with redirect_stderr(messages):
                run(ROOT/"configs/demo.toml", root/"debug", debug=True)
            logged = (root/"debug/progress.log").read_text()
            self.assertEqual(logged, messages.getvalue())
            for label in ("Load frozen embedding encoder", "Encode 6 document chunks", "encode question",
                          "Build exact in-memory vector index", "Build BM25 lexical index",
                          "dense candidate search", "BM25 candidate search", "score retrieval and context",
                          "Write aggregate evaluation summary", "Experiment complete"):
                self.assertIn(label, logged)
            self.assertNotIn("What is employee", logged)
            self.assertNotIn("monthly base salary", logged)
            for mode in ("quiet", "debug"):
                rows = [json.loads(line) for line in (root/mode/"predictions.jsonl").read_text().splitlines()]
                for row in rows:
                    row.pop("timing_seconds")
                if mode == "quiet":
                    expected = rows
                else:
                    self.assertEqual(rows, expected)
            self.assertFalse((root/"quiet/progress.log").exists())

    def test_interrupt_retains_active_stage_in_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoder = MagicMock()
            encoder.describe.return_value = {"provider": "fixture"}
            encoder.encode_documents.side_effect = KeyboardInterrupt
            output = Path(tmp)/"interrupted"
            with patch("raglab.runner.make_encoder", return_value=encoder):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(KeyboardInterrupt):
                        run(ROOT/"configs/demo.toml", output, debug=True)
            manifest = json.loads((output/"manifest.json").read_text())
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(manifest["active_stage"], "Encode 6 document chunks")
            self.assertIn("KeyboardInterrupt", (output/"progress.log").read_text())

    def test_cli_passes_debug_flag(self):
        with patch.object(sys, "argv", ["raglab", "run", "--debug", "--output", "outputs/debug"]):
            with patch("raglab.cli.run", return_value={"records": 1}) as execute:
                with patch("builtins.print"):
                    main()
        self.assertTrue(execute.call_args.kwargs["debug"])


class ProgressTests(unittest.TestCase):
    def test_heartbeat_reports_stage_while_work_is_pending(self):
        observed = threading.Event()
        messages = []
        progress = Progress(enabled=True, heartbeat_seconds=0.01)

        def record(message):
            messages.append(message)
            if message.startswith("WAIT"):
                observed.set()

        with patch.object(progress, "log", side_effect=record):
            with progress.stage("Encode document chunks"):
                self.assertTrue(observed.wait(timeout=2))
        self.assertTrue(any(m.startswith("WAIT  Encode document chunks") for m in messages))
        self.assertTrue(messages[-1].startswith("DONE"))

    def test_model_progress_and_frozen_weights(self):
        model = MagicMock()
        model.device = "cpu"
        model.max_seq_length = 8192
        model.get_sentence_embedding_dimension.return_value = 2
        parameter = MagicMock()
        model.parameters.return_value = [parameter]
        model.encode.return_value.tolist.return_value = [[1.0, 0.0]]
        module = SimpleNamespace(SentenceTransformer=MagicMock(return_value=model))
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            with redirect_stderr(io.StringIO()):
                encoder = SentenceTransformerEncoder({"model": "fixture"}, progress=Progress(enabled=True))
                self.assertEqual(encoder.encode_documents(["text"]), [[1.0, 0.0]])
        parameter.requires_grad_.assert_called_once_with(False)
        self.assertTrue(model.encode.call_args.kwargs["show_progress_bar"])


class CredentialTests(unittest.TestCase):
    def test_repo_file_fallback_and_shell_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/".env"
            path.write_text('# Private settings\nDEEPSEEK_API_KEY="file-placeholder"\n')
            with patch("raglab.credentials.REPO_ENV_PATH", path), patch.dict("os.environ", {}, clear=True):
                self.assertEqual(get_secret("DEEPSEEK_API_KEY"), "file-placeholder")
                with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "shell-placeholder"}):
                    self.assertEqual(get_secret("DEEPSEEK_API_KEY"), "shell-placeholder")
                with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}):
                    self.assertEqual(get_secret("DEEPSEEK_API_KEY"), "")

    def test_missing_file_and_literal_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/".env"
            self.assertEqual(read_env_file(path), {})
            path.write_text("export TOKEN='$(not-executed)'\nOTHER=value=with=equals\n")
            self.assertEqual(read_env_file(path), {"TOKEN": "$(not-executed)", "OTHER": "value=with=equals"})

    def test_invalid_assignments_do_not_echo_secret_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/".env"
            path.write_text("bad-name=private-placeholder\n")
            with self.assertRaisesRegex(ValueError, "^Invalid .env assignment on line 1$"):
                read_env_file(path)

    def test_config_rejects_inline_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"config.toml"
            path.write_text((ROOT/"configs/demo.toml").read_text() + '\napi_key = "secret"\n')
            with self.assertRaises(ValueError):
                read_config(path)


if __name__ == "__main__":
    unittest.main()
