"""Command-line interface for running LexiScape locally and compiling notebooks."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from lexiscape import __version__
from lexiscape.config import load_config
from lexiscape.pipeline import (
    STAGE_ORDER,
    project_status,
    run_cluster,
    run_enrich_metadata,
    run_extract,
    run_index,
    run_network,
    run_parse,
    run_stages,
)
from lexiscape.reader_bundle import export_close_reader_bundle


def _cmd_init(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    template = repo_root / "configs" / "project.example.toml"
    target = Path(args.output)
    if target.exists() and not args.force:
        print(f"❌ Config file already exists: {target} (pass --force to overwrite)")
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    if template.exists():
        content = template.read_text(encoding="utf-8")
        if args.name:
            content = content.replace('name = "Test"', f'name = "{args.name}"', 1)
        if args.corpus:
            content = content.replace('file_path = "data/corpus.csv"', f'file_path = "{args.corpus}"', 1)
        target.write_text(content, encoding="utf-8")
    else:
        shutil.copyfile(template, target)
    print(f"✅ Created LexiScape project config: {target}")
    return 0


def _cmd_build_notebook(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import build_notebook  # type: ignore[import-not-found]

    targets = ["colab", "jupyter"] if args.target == "both" else [args.target]
    for target in targets:
        out_path = build_notebook.build(
            target=target,
            version=args.version,
            output_path=args.output if len(targets) == 1 else None,
        )
        print(f"📓 Built {target} notebook: {out_path}")
    return 0


def _cmd_export_reader(args: argparse.Namespace) -> int:
    if args.config:
        cfg = load_config(args.config)
        project_dir = cfg.paths.project_dir
        project_name = args.name or cfg.safe_project_name
    elif args.project_dir:
        project_dir = Path(args.project_dir)
        project_name = args.name or project_dir.name
    else:
        print("❌ Please pass either --config <project.toml> or --project-dir <folder>.")
        return 1

    ext_map = {"gz": ".json.gz", "json": ".json", "manifest": "_manifest.json"}
    default_out = (
        project_dir / "manifest.json"
        if args.format == "manifest"
        else project_dir / f"{project_name}_close_reader_bundle{ext_map[args.format]}"
    )
    out_path = Path(args.output) if args.output else default_out
    written = export_close_reader_bundle(
        project_dir=project_dir,
        output_path=out_path,
        project_name=project_name,
        fmt=args.format,
        include_xlsx=args.include_xlsx,
    )
    size_kb = written.stat().st_size / 1024.0
    print(f"📦 Exported Close Reader bundle ({args.format}): {written} ({size_kb:.1f} KB)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lexiscape",
        description="LexiScape CLI: local config-driven NLP/network pipeline & dual-target notebook compiler.",
    )
    parser.add_argument("--version", action="version", version=f"lexiscape {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Create a new project TOML config from template.")
    p_init.add_argument("-o", "--output", default="configs/project.toml", help="Destination TOML path.")
    p_init.add_argument("--name", help="Project name.")
    p_init.add_argument("--corpus", help="Path to raw corpus file.")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config.")
    p_init.set_defaults(func=_cmd_init)

    # stage commands
    def add_config_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-c", "--config", required=True, help="Path to project .toml or .json config.")

    p_parse = sub.add_parser("parse", help="Block 1: Parse raw corpus into normalized checkpoint.")
    add_config_arg(p_parse)

    p_extract = sub.add_parser("extract", help="Block 2: Extract candidate terms & export curation CSV/XLSX.")
    add_config_arg(p_extract)
    p_extract.add_argument("--no-export", action="store_true", help="Skip exporting 01_Lexical_Curation.")

    p_cluster = sub.add_parser("cluster", help="Block 2.5: Multilevel semantic clustering & export.")
    add_config_arg(p_cluster)
    p_cluster.add_argument("--no-export", action="store_true", help="Skip exporting 02_Semantic_Clusters.")
    p_cluster.add_argument("--ignore-guardrail", action="store_true", help="Bypass 500-term safety cap.")

    p_index = sub.add_parser("index", help="Block 3: Consolidate curations & build document-term matrix.")
    add_config_arg(p_index)

    p_meta = sub.add_parser("enrich-metadata", help="Append external CSV/Excel metadata onto the parsed corpus.")
    add_config_arg(p_meta)
    p_meta.add_argument("--metadata-file", default=None, help="Path to external metadata .csv/.tsv/.xlsx file.")
    p_meta.add_argument("--corpus-col", default=None, help="Matching key column in the parsed corpus.")
    p_meta.add_argument("--metadata-col", default=None, help="Matching key column in the metadata file.")

    p_network = sub.add_parser("network", help="Final Block: Generate Gephi CSV & .gexf network files.")
    add_config_arg(p_network)

    p_run = sub.add_parser("run", help="Run a contiguous range of stages (e.g., parse..extract or index..network).")
    add_config_arg(p_run)
    p_run.add_argument("--from", dest="start_stage", choices=STAGE_ORDER, default="parse")
    p_run.add_argument("--to", dest="end_stage", choices=STAGE_ORDER, default="extract")
    p_run.add_argument("--ignore-guardrail", action="store_true")

    p_status = sub.add_parser("status", help="Show existing checkpoints and curation files for a project.")
    add_config_arg(p_status)

    p_build = sub.add_parser("build-notebook", help="Compile self-contained Colab and/or JupyterLab .ipynb.")
    p_build.add_argument(
        "--target",
        choices=["colab", "jupyter", "both"],
        default="both",
        help="Target runtime notebook to compile.",
    )
    p_build.add_argument("--version", default="1.2", help="Version label stamped into filename and Cell 0.")
    p_build.add_argument("-o", "--output", default=None, help="Explicit output .ipynb path (single target only).")
    p_build.set_defaults(func=_cmd_build_notebook)

    p_reader = sub.add_parser(
        "export-reader",
        help="Read-only: package existing project exports into a portable Close Reader bundle (.json.gz, .json, or manifest.json).",
    )
    p_reader.add_argument("-c", "--config", default=None, help="Path to project .toml/.json config.")
    p_reader.add_argument("--project-dir", default=None, help="Path to an existing project or LS_exports/ folder.")
    p_reader.add_argument("--name", default=None, help="Display project name stored in the bundle.")
    p_reader.add_argument(
        "--format",
        choices=["gz", "json", "manifest"],
        default="gz",
        help="Bundle format: gz (.json.gz, smallest), json (for GitHub Gist), or manifest (manifest.json).",
    )
    p_reader.add_argument("--include-xlsx", action="store_true", help="Include .xlsx workbook even when CSVs exist.")
    p_reader.add_argument("-o", "--output", default=None, help="Destination file path.")
    p_reader.set_defaults(func=_cmd_export_reader)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if hasattr(args, "func"):
        return int(args.func(args))

    cfg = load_config(args.config)
    if args.command == "parse":
        run_parse(cfg)
    elif args.command == "extract":
        run_extract(cfg, export_curation=not args.no_export)
    elif args.command == "cluster":
        run_cluster(cfg, export_curation=not args.no_export, ignore_guardrail=args.ignore_guardrail)
    elif args.command == "index":
        run_index(cfg)
    elif args.command == "enrich-metadata":
        run_enrich_metadata(
            cfg,
            metadata_file=args.metadata_file,
            corpus_join_col=args.corpus_col,
            metadata_join_col=args.metadata_col,
        )
    elif args.command == "network":
        run_network(cfg)
    elif args.command == "run":
        run_stages(
            cfg,
            start_stage=args.start_stage,
            end_stage=args.end_stage,
            ignore_guardrail=args.ignore_guardrail,
        )
    elif args.command == "status":
        project_status(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
