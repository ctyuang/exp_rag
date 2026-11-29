from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapters import import_legalbench
from .datasets.crud import import_crud
from .datasets.parquet_retrieval import import_duretrieval
from .datasets.finrag_text import import_finrag_text
from .datasets.legal_retrieval import import_lecard
from .datasets.public import import_policyqa, import_qmsum, import_tatqa, import_financebench, import_rgb
from .data import load_dataset
from .runner import run
from .benchmark import benchmark_encoder
from .experiments.suite import plan_suite, run_suite
from .experiments.report import report
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-encoder enterprise RAG experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("run", help="Run retrieval and optional answer generation")
    experiment.add_argument("--config", type=Path, default=Path("configs/deepseek.toml"),
                            help="Experiment TOML (default: configs/deepseek.toml, relative to cwd)")
    experiment.add_argument("--output", type=Path, required=True, help="New directory; existing runs are never overwritten")
    experiment.add_argument("--debug", action="store_true",
                            help="Print timestamped stages, embedding progress and 10-second heartbeats; save progress.log")
    suite = commands.add_parser("run-suite", help="Run a method × corpus × encoder experiment matrix")
    suite.add_argument("--config", type=Path, required=True)
    suite.add_argument("--output", type=Path)
    suite.add_argument("--dry-run", action="store_true", help="Show resolved plan without loading models or calling APIs")
    suite.add_argument("--debug", action="store_true")
    prepare = commands.add_parser("prepare", help="Prepare chunks, document embeddings and indexes without LLM calls")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--debug", action="store_true")
    comparison = commands.add_parser("report", help="Compare completed runs without model or API calls")
    comparison.add_argument("--runs", type=Path, nargs="+", required=True)
    comparison.add_argument("--output", type=Path, required=True)
    benchmark = commands.add_parser("benchmark-encoder", help="Time a sample of chunks before a full encoding run; no LLM API calls")
    benchmark.add_argument("--config", type=Path, default=Path("configs/cpu-english.toml"))
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--sample-size", type=int, default=256)
    benchmark.add_argument("--debug", action="store_true")
    validate = commands.add_parser("validate", help="Check normalized corpus, queries, and evidence")
    validate.add_argument("--corpus", type=Path, required=True)
    validate.add_argument("--queries", type=Path, required=True)
    importer = commands.add_parser("import-legalbench", help="Import an already downloaded official data archive")
    importer.add_argument("--root", type=Path, required=True, help="Directory containing corpus/ and benchmarks/")
    importer.add_argument("--output", type=Path, required=True)
    public = commands.add_parser("import-corpus", help="Normalize a downloaded public QA dataset")
    public.add_argument("--dataset", choices=["policyqa", "qmsum", "tatqa", "financebench", "cmrc2018", "rgb", "lecardv2", "crud", "duretrieval-cmteb", "finrag-text"], required=True)
    public.add_argument("--root", type=Path, required=True)
    public.add_argument("--output", type=Path, required=True)
    public.add_argument("--split", default=None)
    public.add_argument("--qrels-root", type=Path)
    public.add_argument("--pdfs", type=Path)
    public.add_argument("--language", choices=["zh", "en"], default="zh")
    public.add_argument("--candidates", type=Path, help="Extracted LeCaRDv2 candidate-case directory")
    public.add_argument("--extraction-dir", type=Path, default=Path("artifacts/pdf-text"))
    args = parser.parse_args()
    try:
        if args.command == "run":
            summary = run(args.config, args.output, debug=args.debug)
            print(f"Completed {summary['records']} query/method records. Artifacts: {args.output.resolve()}")
        elif args.command == "run-suite":
            if args.dry_run:
                plan = plan_suite(args.config)
                print(json.dumps({"suite": plan["id"], "runs": [{k: v for k, v in e.items() if k not in {"config", "sources"}} for e in plan["entries"]]}, indent=2))
            else:
                if args.output is None:
                    raise ValueError("run-suite requires --output unless --dry-run is used")
                plan = run_suite(args.config, args.output, debug=args.debug)
                print(f"Completed suite {plan['id']}: {len(plan['entries'])} runs. Results: {args.output.resolve()}")
        elif args.command == "prepare":
            run(args.config, args.output, debug=args.debug, prepare_only=True)
            print(f"Preparation complete: {args.output.resolve()}")
        elif args.command == "report":
            rows = report(args.runs, args.output)
            print(f"Compared {len(rows)} method/language groups: {args.output.resolve()}")
        elif args.command == "benchmark-encoder":
            benchmark_report = benchmark_encoder(args.config, args.output, args.sample_size, debug=args.debug)
            print(f"{benchmark_report['chunks_per_second']:.2f} chunks/s; estimated full-corpus encoding: "
                  f"{benchmark_report['estimated_full_corpus_seconds']/3600:.2f} hours. Report: {args.output.resolve()}")
        elif args.command == "validate":
            documents, queries = load_dataset(args.corpus, args.queries)
            print(f"Valid: {len(documents)} documents, {len(queries)} queries")
        elif args.command == "import-corpus":
            if args.dataset == "duretrieval-cmteb":
                if args.qrels_root is None:raise ValueError("DuRetrieval requires --qrels-root")
                manifest = import_duretrieval(args.root, args.output, qrels_root=args.qrels_root)
            elif args.dataset == "finrag-text":
                if args.pdfs is None:raise ValueError("FinRAG text adaptation requires --pdfs")
                manifest = import_finrag_text(args.root, args.output, pdfs=args.pdfs, language=args.language, extraction_dir=args.extraction_dir)
            elif args.dataset == "crud":
                manifest = import_crud(args.root, args.output)
            elif args.dataset == "lecardv2":
                if args.candidates is None:raise ValueError("LeCaRDv2 requires --candidates")
                manifest = import_lecard(args.root, args.output, candidates=args.candidates)
            elif args.dataset == "financebench":
                manifest = import_financebench(args.root, args.output, extraction_dir=args.extraction_dir)
            elif args.dataset == "rgb":
                manifest = import_rgb(args.root, args.output)
            elif args.dataset == "tatqa":
                manifest = import_tatqa(args.root, args.output)
            elif args.dataset == "qmsum":
                manifest = import_qmsum(args.root, args.output, split=args.split or "test")
            else:
                manifest = import_policyqa(args.root, args.output, split=args.split or ("dev" if args.dataset == "cmrc2018" else "test"),
                                           language="zh" if args.dataset == "cmrc2018" else "en", cmrc=args.dataset == "cmrc2018")
            print(f"Imported {manifest['dataset']}: {manifest['documents']} documents, {manifest['queries']} queries; {len(manifest['issues'])} flagged issues")
        else:
            manifest = import_legalbench(args.root, args.output)
            print(f"Imported {manifest['documents']} documents and {manifest['queries']} queries")
    except KeyboardInterrupt:
        print("Interrupted. Any initialized run manifest records its last active stage.", file=sys.stderr)
        raise SystemExit(130) from None
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
