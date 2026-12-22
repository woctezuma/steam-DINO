import argparse
import json
from pathlib import Path

from .artifacts import download_verified, verify_manifest, write_manifest
from .config import MODEL_CONFIGS, get_model_config
from .evaluation import evaluate_rankings, format_comparison_markdown
from .smoke import smoke_test_paths
from .workflow import (
    benchmark_index,
    compare_indexes,
    export_matches,
    extract_directory,
    find_unique_games,
    load_feature_index,
    similar_games,
)


def _print_json(value) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _string_lists(payload: dict) -> dict:
    return {
        str(query): [str(item) for item in values]
        for query, values in payload.items()
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="steam-dino")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("configs")

    smoke = subparsers.add_parser("smoke-test")
    smoke.add_argument("images", nargs="+")
    smoke.add_argument("--model", default="SimpleS16", choices=sorted(MODEL_CONFIGS))
    smoke.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda"))
    smoke.add_argument("--checkpoint-sha256")
    smoke.add_argument("--k", type=int, default=1)

    extract = subparsers.add_parser("extract")
    extract.add_argument("--image-dir", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--model", default="SimpleS16", choices=sorted(MODEL_CONFIGS))
    extract.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    extract.add_argument("--batch-size", type=int, default=16)
    extract.add_argument("--checkpoint-sha256")

    search = subparsers.add_parser("search")
    search.add_argument("--features", required=True)
    search.add_argument("--query-app-id", required=True)
    search.add_argument("--k", type=int, default=10)

    unique = subparsers.add_parser("unique")
    unique.add_argument("--features", required=True)
    unique.add_argument("--limit", type=int, default=250)

    export = subparsers.add_parser("export")
    export.add_argument("--features", required=True)
    export.add_argument("--output-dir", required=True)
    export.add_argument("--neighbors", type=int, default=100)
    export.add_argument("--batch-size", type=int, default=128)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--rankings", required=True)
    evaluate.add_argument("--relevance", required=True)
    evaluate.add_argument("--k", type=int, default=10)
    evaluate.add_argument("--include-query", action="store_true")

    benchmark = subparsers.add_parser("benchmark")
    benchmark.add_argument("--features", required=True)
    benchmark.add_argument("--k", type=int, default=10)
    benchmark.add_argument("--query-count", type=int, default=32)
    benchmark.add_argument("--batch-size", type=int, default=128)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--features", nargs="+", required=True)
    compare.add_argument("--relevance", required=True)
    compare.add_argument("--k", type=int, default=10)
    compare.add_argument("--ranking-depth", type=int, default=100)
    compare.add_argument("--query-count", type=int, default=32)
    compare.add_argument("--batch-size", type=int, default=128)
    compare.add_argument("--format", choices=("markdown", "json"), default="markdown")

    checksum = subparsers.add_parser("checksum")
    checksum.add_argument("paths", nargs="+")
    checksum.add_argument("--output", required=True)
    checksum.add_argument("--root", default=".")

    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--root", default=".")

    download = subparsers.add_parser("download")
    download.add_argument("--url", required=True)
    download.add_argument("--output", required=True)
    download.add_argument("--sha256", required=True)
    download.add_argument("--size", type=int)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "configs":
        _print_json([config.to_dict() for config in MODEL_CONFIGS.values()])
    elif args.command == "smoke-test":
        _print_json(
            smoke_test_paths(
                args.images,
                get_model_config(args.model),
                device=args.device,
                checkpoint_sha256=args.checkpoint_sha256,
                k=args.k,
            )
        )
    elif args.command == "extract":
        index = extract_directory(
            args.image_dir,
            args.output,
            get_model_config(args.model),
            device=args.device,
            batch_size=args.batch_size,
            checkpoint_sha256=args.checkpoint_sha256,
        )
        _print_json(
            {
                "app_ids": len(index.app_ids),
                "feature_shape": list(index.features.shape),
                "features": args.output,
                "metadata": str(Path(args.output).with_suffix(".json")),
            }
        )
    elif args.command == "search":
        index = load_feature_index(args.features)
        _print_json(similar_games(index, args.query_app_id, k=args.k))
    elif args.command == "unique":
        index = load_feature_index(args.features)
        _print_json(find_unique_games(index, limit=args.limit))
    elif args.command == "export":
        index = load_feature_index(args.features)
        _print_json(
            export_matches(
                index,
                args.output_dir,
                num_neighbors=args.neighbors,
                batch_size=args.batch_size,
            )
        )
    elif args.command == "evaluate":
        rankings = _string_lists(
            json.loads(Path(args.rankings).read_text(encoding="utf-8"))
        )
        relevance = _string_lists(
            json.loads(Path(args.relevance).read_text(encoding="utf-8"))
        )
        _print_json(
            evaluate_rankings(
                rankings,
                relevance,
                k=args.k,
                exclude_query=not args.include_query,
            ).to_dict()
        )
    elif args.command == "benchmark":
        index = load_feature_index(args.features)
        _print_json(
            benchmark_index(
                index,
                k=args.k,
                query_count=args.query_count,
                batch_size=args.batch_size,
            )
        )
    elif args.command == "compare":
        indexes = [load_feature_index(path) for path in args.features]
        relevance = _string_lists(
            json.loads(Path(args.relevance).read_text(encoding="utf-8"))
        )
        rows = compare_indexes(
            indexes,
            relevance,
            k=args.k,
            ranking_depth=args.ranking_depth,
            query_count=args.query_count,
            batch_size=args.batch_size,
        )
        if args.format == "json":
            _print_json(rows)
        else:
            print(format_comparison_markdown(rows))
    elif args.command == "checksum":
        output = write_manifest(args.paths, args.output, root=args.root)
        _print_json({"manifest": str(output)})
    elif args.command == "verify":
        verified = verify_manifest(args.manifest, root=args.root)
        _print_json({"verified_files": len(verified)})
    elif args.command == "download":
        output = download_verified(
            args.url,
            args.output,
            args.sha256,
            expected_size=args.size,
        )
        _print_json({"downloaded": str(output)})


if __name__ == "__main__":
    main()
