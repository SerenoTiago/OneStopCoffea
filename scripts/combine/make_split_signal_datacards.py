#!/usr/bin/env python3
"""Create one CombineDatacard postprocessing job per split T2tt signal.

Run this from the repository after entering the normal analysis environment.
The script intentionally does not manage .venv or call uv directly.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import subprocess
import sys
from pathlib import Path


SIGNAL_RE = re.compile(
    r"2stop_(?P<dataset_stop>\d+)_\d+_splitLSP__signal_T2tt_"
    r"(?P<mstop>\d+)_(?P<mlsp>\d+)(?:_(?P<shard>\d+))?\.result$"
)

# Analysis configurations that produced the result files: their dataset
# definitions are the expected inputs of the strict completeness check
# (relative to the repository, independent of the working directory).
REPO = Path(__file__).resolve().parents[2]
DEFAULT_COMPLETENESS_CONFIGS = tuple(str(REPO / c) for c in (
    "configurations/production/hadronic_susy/backgrounds_corrected.yaml",
    "configurations/production/hadronic_susy/split_signals.yaml",
))

DEFAULT_BACKGROUNDS = (
    "qcd_inclusive_2024",
    "tt_hadronic_2024",
    "tt_semileptonic_2024",
    "tt_dileptonic_2024",
    "single_top_2024",
    "wjets_2024",
    "zjets_2024",
    "diboson_2024",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and optionally run per-signal CombineDatacard "
            "postprocessing configs for split T2tt signal results."
        )
    )
    parser.add_argument(
        "results_dirs",
        type=Path,
        nargs="+",
        metavar="results_dir",
        help=(
            "Directory (or directories, e.g. a main production and its patch "
            "outputs) containing background and split signal .result files. "
            "All matching files of all directories are combined; the strict "
            "completeness check runs over exactly the combined inputs."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_products/combine/split_signals"),
        help="Directory where datacard directories will be written.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(".application_data/generated_postprocess/split_signals"),
        help="Directory for generated per-signal postprocessing YAML files.",
    )
    parser.add_argument(
        "--background",
        action="append",
        dest="backgrounds",
        default=[],
        help=(
            "Background dataset_name to include. May be repeated. "
            "Defaults to the current hadronic SUSY 2024 backgrounds."
        ),
    )
    parser.add_argument(
        "--signal-glob",
        default="2stop_*_splitLSP__signal_T2tt_*.result",
        help="Glob used to discover split signal result files inside results_dir.",
    )
    parser.add_argument(
        "--inputs-glob",
        default="*.result",
        help="Glob of result files to pass to ./osca postprocess.",
    )
    parser.add_argument(
        "--channel",
        default="bins_hadsusy",
        help="Combine channel name used by the CombineDatacard postprocessor.",
    )
    parser.add_argument(
        "--osca",
        default="./osca",
        help="Path to the osca executable. Run inside your normal setup environment.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=None,
        help="Forwarded to ./osca postprocess --parallel.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of independent signal-point postprocessing commands to run concurrently.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually run ./osca postprocess for each generated YAML.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate datacards even if the target datacard already exists.",
    )
    parser.add_argument(
        "--allow-missing-backgrounds",
        action="store_true",
        help="Continue even if one or more requested background datasets are absent.",
    )
    parser.add_argument(
        "--luminosity-override",
        type=float,
        help=(
            "Normalize all MC inputs to this luminosity in fb^-1 instead of "
            "the luminosity stored in their era metadata. Use this only for "
            "an explicitly labelled luminosity projection."
        ),
    )
    parser.add_argument(
        "--completeness-config",
        action="append",
        dest="completeness_configs",
        default=None,
        help=(
            "Analysis configuration defining the expected inputs for the strict "
            "completeness check (repeatable). Defaults to the hadronic SUSY "
            "production background and split-signal configurations."
        ),
    )
    parser.add_argument(
        "--completeness-snapshot",
        action="append",
        dest="completeness_snapshots",
        default=None,
        help=(
            "Expected-input snapshot (expected_inputs.json) of the original production "
            "(repeatable, e.g. backgrounds and signals). Replaces the live dataset "
            "definitions of --completeness-config; the two are exclusive."
        ),
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help=(
            "DIAGNOSTICS ONLY: accept incomplete inputs (data never extrapolated, "
            "incomplete MC normalized over its processed subset, i.e. extrapolated). "
            "Outputs and configs go to *_DIAGNOSTIC directories. Without it, every "
            "datacard requires complete signal and background results."
        ),
    )
    parser.add_argument(
        "--auto-mc-stats",
        type=int,
        default=0,
        help=(
            "Event threshold for Combine '* autoMCStats' MC-statistical nuisances "
            "(default: 0). Pass a negative value to omit the line."
        ),
    )
    return parser.parse_args()


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def collect_paths(results_dirs, pattern: str) -> list[Path]:
    """Files matching ``pattern`` in every directory, each physical file once
    (a directory listed twice does not duplicate its files; distinct copies
    of the same result are left for the completeness check to reject)."""
    if isinstance(results_dirs, (str, Path)):
        results_dirs = [results_dirs]
    seen, out = set(), []
    for d in results_dirs:
        for path in sorted(Path(d).glob(pattern)):
            key = path.resolve()
            if key not in seen:
                seen.add(key)
                out.append(path)
    return out


def discover_signals(results_dirs, signal_glob: str) -> list[dict[str, object]]:
    grouped: dict[tuple[int, int], dict[str, object]] = {}
    for path in collect_paths(results_dirs, signal_glob):
        match = SIGNAL_RE.match(path.name)
        if not match:
            continue
        mstop = int(match.group("mstop"))
        mlsp = int(match.group("mlsp"))
        info = grouped.setdefault(
            (mstop, mlsp),
            {
                "paths": [],
                "mstop": mstop,
                "mlsp": mlsp,
                "sample_name": f"signal_T2tt_{mstop}_{mlsp}",
            },
        )
        paths = info["paths"]
        assert isinstance(paths, list)
        paths.append(path)
    return sorted(grouped.values(), key=lambda item: (item["mstop"], item["mlsp"]))


NORMALIZATION_FILE = "signal_normalization.json"


def signal_cross_section_fb(paths: list[Path]) -> float:
    """Return the x_sec stored in the signal .result metadata.

    The analyzer scales MC with the cross section recorded when the result was
    produced, not with the current dataset YAML, so this is the normalization
    the datacard actually carries.
    """
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.append(str(repo_root))
    from analyzer.core.results import loadResults
    from analyzer.utils.structure_tools import globWithMeta

    values = set()
    for path in paths:
        results = loadResults([str(path)], peek_only=True)
        for _, meta in globWithMeta(results, ("*", "*", "_provenance")):
            values.add(float(meta["x_sec"]))
    if len(values) != 1:
        raise ValueError(f"Expected one x_sec across {paths}, found {sorted(values)}")
    return values.pop()


def write_normalization_record(point_dir: Path, signal_paths: list[Path]) -> None:
    point_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "x_sec_fb": signal_cross_section_fb(signal_paths),
        "signal_results": [str(path.resolve()) for path in signal_paths],
    }
    (point_dir / NORMALIZATION_FILE).write_text(json.dumps(record, indent=2) + "\n")


def yaml_for_signal(
    *,
    signal: dict[str, object],
    output_dir: Path,
    channel: str,
    backgrounds: list[str],
    luminosity_override: float | None = None,
    auto_mc_stats: int | None = 0,
    completeness_configs: list[str] | tuple[str, ...] = DEFAULT_COMPLETENESS_CONFIGS,
    diagnostic: bool = False,
    completeness_snapshots: list[str] | tuple[str, ...] | None = None,
) -> str:
    mstop = int(signal["mstop"])
    mlsp = int(signal["mlsp"])
    point_dir = (
        output_dir
        / f"mStop-{mstop}"
        / f"T2tt_mStop-{mstop}_mLSP-{mlsp}"
    )

    background_lines = "\n".join(
        f"                - {{dataset_name: \"{name}\"}}" for name in backgrounds
    )

    luminosity_line = ""
    if luminosity_override is not None:
        if luminosity_override <= 0:
            raise ValueError("luminosity_override must be positive")
        luminosity_line = f"  luminosity_override: {luminosity_override:g}\n"

    auto_mc_stats_line = (
        f"      auto_mc_stats: {auto_mc_stats}\n"
        if auto_mc_stats is not None and auto_mc_stats >= 0
        else ""
    )

    require = [f"2stop_{mstop}_2024_splitLSP/signal_T2tt_{mstop}_{mlsp}", *backgrounds]
    if not diagnostic:
        completeness_lines = "  completeness:\n    mode: strict\n"
    else:
        completeness_lines = (
            "  # DIAGNOSTIC: incomplete inputs accepted; not a final physics product.\n"
            "  completeness:\n    mode: diagnostic\n"
        )
    if completeness_snapshots:
        completeness_lines += f"    expected_snapshots: {json.dumps([str(c) for c in completeness_snapshots])}\n"
    else:
        completeness_lines += f"    analysis_configs: {json.dumps([str(c) for c in completeness_configs])}\n"
    completeness_lines += f"    require: {json.dumps(require)}\n"

    return f"""Postprocessing:
{luminosity_line}  # This override changes MC yields and plot metadata; it is not just a label.
{completeness_lines}  processors:
    - name: CombineDatacard
      channel: {channel}
{auto_mc_stats_line}      inputs:
        - "*/*/*/SearchBinYield"
      structure:
        select: {{dataset_name: "*", name: "SearchBinYield"}}
        group: {{pipeline: "*", era.name: "*", name: "*"}}
        subgroups:
          signal:
            select: {{dataset_name: "2stop_{mstop}_2024_splitLSP"}}
          observation:
            select: {{dataset_name: "re:^$"}}
          background:
            select:
              or_exprs:
{background_lines}
      output_name: "{point_dir}"
"""


def run_postprocess(
    *,
    osca: str,
    config_path: Path,
    input_paths: list[Path],
    parallel: int | None,
) -> int:
    cmd = [osca, "postprocess", str(config_path), *(str(path) for path in input_paths)]
    if parallel is not None:
        cmd.extend(["--parallel", str(parallel)])
    print("Running:", " ".join(shell_quote(part) for part in cmd), flush=True)
    return subprocess.run(cmd).returncode


def input_paths_for_signal(
    *,
    signal: dict[str, object],
    all_inputs: list[Path],
    backgrounds: list[str],
) -> list[Path]:
    signal_paths = [Path(path) for path in signal["paths"]]
    background_prefixes = tuple(f"{name}__" for name in backgrounds)
    background_paths = [
        path for path in all_inputs if path.name.startswith(background_prefixes)
    ]
    return [*signal_paths, *background_paths]


def main() -> int:
    args = parse_args()
    results_dirs = [d.resolve() for d in args.results_dirs]
    if args.completeness_snapshots and args.completeness_configs:
        print("ERROR: give --completeness-config or --completeness-snapshot, not both", file=sys.stderr)
        return 2
    if args.allow_missing_backgrounds and not args.diagnostic:
        print("ERROR: --allow-missing-backgrounds requires --diagnostic: final (strict) datacards "
              "need every required background", file=sys.stderr)
        return 2
    output_dir = args.output_dir.resolve()
    config_dir = args.config_dir.resolve()
    if args.diagnostic:  # never mistaken for final products
        output_dir, config_dir = (d.with_name(d.name + "_DIAGNOSTIC") for d in (output_dir, config_dir))
        print(f"DIAGNOSTIC datacards (incomplete inputs accepted, not final): {output_dir}")
    backgrounds = args.backgrounds or list(DEFAULT_BACKGROUNDS)

    missing_dirs = [d for d in results_dirs if not d.is_dir()]
    if missing_dirs:
        print(f"ERROR: results_dir does not exist: {', '.join(map(str, missing_dirs))}", file=sys.stderr)
        return 2

    input_paths = collect_paths(results_dirs, args.inputs_glob)
    if not input_paths:
        print(
            f"ERROR: no input files matched {args.inputs_glob!r} in {', '.join(map(str, results_dirs))}",
            file=sys.stderr,
        )
        return 2

    signals = discover_signals(results_dirs, args.signal_glob)
    if not signals:
        print(
            f"ERROR: no split signal result files matched {args.signal_glob!r} in {', '.join(map(str, results_dirs))}",
            file=sys.stderr,
        )
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(signals)} split signal result files.")
    print(f"Found {len(input_paths)} total result files in {len(results_dirs)} directory(ies).")
    print(f"Datacard output root: {output_dir}")
    print(f"Generated config root: {config_dir}")

    failures = 0
    jobs: list[tuple[dict[str, object], Path, list[Path]]] = []
    for signal in signals:
        mstop = int(signal["mstop"])
        mlsp = int(signal["mlsp"])
        config_path = (
            config_dir
            / f"mStop-{mstop}"
            / f"combine_T2tt_mStop-{mstop}_mLSP-{mlsp}.yaml"
        )
        config_path.parent.mkdir(parents=True, exist_ok=True)
        datacard_path = (
            output_dir
            / f"mStop-{mstop}"
            / f"T2tt_mStop-{mstop}_mLSP-{mlsp}"
            / f"datacard_{args.channel}.txt"
        )

        config_text = yaml_for_signal(
            signal=signal,
            output_dir=output_dir,
            channel=args.channel,
            backgrounds=backgrounds,
            luminosity_override=args.luminosity_override,
            auto_mc_stats=args.auto_mc_stats,
            completeness_configs=[
                str(Path(c).resolve())
                for c in (args.completeness_configs or DEFAULT_COMPLETENESS_CONFIGS)
            ],
            diagnostic=args.diagnostic,
            completeness_snapshots=[str(Path(c).resolve()) for c in (args.completeness_snapshots or [])],
        )
        config_path.write_text(config_text)
        current_inputs = input_paths_for_signal(
            signal=signal, all_inputs=input_paths, backgrounds=backgrounds
        )

        found_backgrounds = {
            path.name.split("__", 1)[0]
            for path in current_inputs
            if path not in signal["paths"] and "__" in path.name
        }
        missing_backgrounds = sorted(set(backgrounds) - found_backgrounds)
        if missing_backgrounds:
            msg = (
                "No .result files found for backgrounds: "
                + ", ".join(missing_backgrounds)
            )
            if args.allow_missing_backgrounds:
                print(f"WARNING: {msg}", file=sys.stderr)
            else:
                print(f"ERROR: {msg}", file=sys.stderr)
                print(
                    "Put the background .result files in the same results_dir, "
                    "or pass --allow-missing-backgrounds if this is intentional.",
                    file=sys.stderr,
                )
                return 2

        if datacard_path.exists() and not args.overwrite:
            print(f"Skipping existing datacard: {datacard_path}")
            continue

        if args.run:
            write_normalization_record(
                datacard_path.parent, [Path(path) for path in signal["paths"]]
            )
            jobs.append((signal, config_path, current_inputs))
        else:
            cmd = [
                args.osca,
                "postprocess",
                str(config_path),
                *(str(p) for p in current_inputs),
            ]
            if args.parallel is not None:
                cmd.extend(["--parallel", str(args.parallel)])
            print("Prepared:", " ".join(shell_quote(part) for part in cmd))

    if args.run:
        def execute(job: tuple[dict[str, object], Path, list[Path]]) -> tuple[dict[str, object], int]:
            signal, config_path, current_inputs = job
            return signal, run_postprocess(
                osca=args.osca,
                config_path=config_path,
                input_paths=current_inputs,
                parallel=args.parallel,
            )

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
            futures = [executor.submit(execute, job) for job in jobs]
            for future in as_completed(futures):
                signal, rc = future.result()
                if rc != 0:
                    failures += 1
                    print(
                        f"ERROR: postprocess failed for mStop={signal['mstop']}, "
                        f"mLSP={signal['mlsp']} with exit code {rc}",
                        file=sys.stderr,
                    )

    if failures:
        print(f"Completed with {failures} failed postprocess jobs.", file=sys.stderr)
        return 1

    if not args.run:
        print("Dry run only. Add --run to execute the generated postprocessing jobs.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
