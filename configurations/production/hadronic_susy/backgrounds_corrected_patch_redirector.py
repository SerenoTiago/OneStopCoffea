"""Patch configuration for backgrounds_corrected.yaml productions.

The analysis (pipelines, event collections, normalization, executors) is
backgrounds_corrected.yaml loaded verbatim.  The only difference is the
replica choice of files that are resolved anew by ``osca patch`` (files with
no processed chunk): they are read through the FNAL XRootD redirector instead
of a Rucio site replica, and the redirector URL is added to every file's
replicas so that later patch rounds recognize files already processed
through it.  Completeness and merging identify files by their
logical name, so results read through the redirector combine with the
original production.

Reason (2026-11-28 production): 70 files failed at cmsdcadisk.fnal.gov with
"[FATAL] Invalid address" (FNAL is a priority site, so a plain patch would
choose the same replica again), 44 at xrootdgw.brunel.ac.uk with "Unable to
locate", and a few at other sites; all tested failures open through
cmsxrootd.fnal.gov.  Same mechanism as the replica override in
configurations/diagnostics/run3_2024_1l_nomt_diagnostics.py.
"""

from pathlib import Path

from analyzer.utils.yamlload import loadTemplateYaml

REDIRECTOR = "root://cmsxrootd.fnal.gov/"


def _install_redirector_override():
    import analyzer.core.event_collection as ec

    if getattr(ec.decideFile, "_redirector_override", False):
        return

    def decideFile(possible_files, location_priorities=None):
        path = next(iter(possible_files))
        return REDIRECTOR + "/store/" + path.split("/store/", 1)[1]

    original_replicas = ec.getDasFileSet

    def getDasFileSet(dataset):
        # The redirector URL counts as a replica, so files already processed
        # through it (in an earlier patch round) are recognized as present.
        return [{**r, REDIRECTOR + "/store/" + next(iter(r)).split("/store/", 1)[1]: "redirector"}
                for r in original_replicas(dataset)]

    decideFile._redirector_override = True
    ec.decideFile = decideFile
    ec.getDasFileSet = getDasFileSet


_install_redirector_override()

ANALYSIS = loadTemplateYaml(Path(__file__).with_name("backgrounds_corrected.yaml"))
