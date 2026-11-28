from rich.console import Console
from rich.style import Style
from rich.table import Table


def renderStatuses(statuses, all_samples, threshold=1.0, only_bad=False):

    console = Console()
    present = set((x.dataset_name, x.sample_name) for x in statuses)
    missing = sorted(all_samples - present)

    table = Table(title="Processing Status")
    for x in ("Dataset Name", "Sample Name", "% Complete", "Processed", "Total"):
        table.add_column(x)

    for status in statuses:
        expected = status.events_expected
        found = status.events_found
        expected - found
        percent = round(found / expected * 100, 2)
        frac_done = found / expected
        done = (frac_done >= threshold) and (frac_done <= 1.0)

        if only_bad and done:
            continue

        table.add_row(
            status.dataset_name,
            status.sample_name,
            str(percent),
            f"{found}",
            f"{expected}",
            style=Style(color="green" if done else "red"),
        )
    for dataset_name, sample_name in missing:
        table.add_row(
            dataset_name,
            sample_name,
            "Missing",
            "Missing",
            "Missing",
            style=Style(color="red"),
        )

    console.print(table)


def renderCompleteness(report, only_bad=False):
    """Table of a ``CompletenessReport`` (analyzer.core.completeness)."""
    console = Console()
    table = Table(title=f"Result completeness: {report.status.upper()} "
                        f"(expected inputs from {report.expected_source or 'nothing'}: {', '.join(report.configs)})")
    for x in ("Dataset", "Sample", "Status", "Processed", "Expected", "Files", "Details"):
        table.add_column(x)
    for s in report.samples.values():
        if only_bad and s.complete:
            continue
        files = f"{s.n_files_with_provenance}/{s.n_expected_files if s.n_expected_files is not None else '?'}"
        details = "; ".join(s.issues[:3])
        if s.missing_files:
            details += f"; e.g. missing {s.missing_files[0]}"
        if s.incomplete_files:
            f, r = next(iter(s.incomplete_files.items()))
            details += f"; e.g. {f} missing entries {r[:3]}"
        table.add_row(s.dataset_name, s.sample_name, s.status, str(s.processed_events),
                      str(s.expected_events), files, details,
                      style=Style(color="green" if s.complete else "red"))
    console.print(table)
    console.print(report.describe())
