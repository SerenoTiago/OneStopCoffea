"""Redirector patch configuration for the run3_2024_cr_diagnostics campaigns.

The analysis (pipelines, histograms, selections, event collections and
executor) is run3_2024_cr_diagnostics.py loaded unchanged.  Only the replica
used by ``osca patch`` differs: missing work is read through the FNAL XRootD
redirector instead of the FNAL dCache door, which fails for some 2024 JetMET
files with "[FATAL] Invalid address" (2026-11-18, 11-21, 11-29).  Same
mechanism as configurations/production/hadronic_susy/
backgrounds_corrected_patch_redirector.py, extended to partially processed
files:

* files with no processed chunk: ``decideFile`` returns the redirector URL;
* the redirector URL is added to every file's DAS replicas, so files already
  processed through it are recognized as present;
* partially processed files: ``osca patch`` would retry their missing chunks
  at the recorded URL.  Their provenance is merged per logical file name
  (entry ranges of all replicas united, keyed by the redirector URL) before
  the missing chunks are computed, so only entry ranges processed through no
  replica at all are processed, through the redirector.

Results combine with the original ones: completeness and the luminosity /
verification scripts identify files by logical name (from ``/store/`` on).

Usage:  ./osca patch <all .result files> -o <dir> \\
            -c configurations/diagnostics/run3_2024_cr_diagnostics_patch_redirector.py \\
            -e <executor of run3_2024_cr_diagnostics.py> --filter-dataset data_JetMET_2024
"""

import copy
import runpy
from pathlib import Path

REDIRECTOR = "root://cmsxrootd.fnal.gov/"


def to_redirector(path):
    return REDIRECTOR + "/store/" + path.split("/store/", 1)[1]


def _install_redirector_override():
    import analyzer.core.event_collection as ec
    import analyzer.core.running as running

    if getattr(ec.decideFile, "_cr_redirector_override", False):
        return

    def decideFile(possible_files, location_priorities=None):
        return to_redirector(next(iter(possible_files)))

    original_replicas = ec.getDasFileSet

    def getDasFileSet(dataset):
        return [{**r, to_redirector(next(iter(r))): "redirector"} for r in original_replicas(dataset)]

    original_missing = ec.buildMissingFileset

    def buildMissingFileset(source, file_set, location_priorities=None):
        merged = ec.FileSet(files={})
        for path, info in file_set.files.items():
            one = copy.deepcopy(info)
            one.file_path = to_redirector(path)
            merged += ec.FileSet(files={one.file_path: one})  # unites ranges; checks nevents/chunk size
        return original_missing(source, merged, location_priorities=location_priorities)

    decideFile._cr_redirector_override = True
    ec.decideFile = decideFile
    ec.getDasFileSet = getDasFileSet
    ec.buildMissingFileset = buildMissingFileset
    running.buildMissingFileset = buildMissingFileset  # imported by name in running.py


_install_redirector_override()

ANALYSIS = runpy.run_path(str(Path(__file__).with_name("run3_2024_cr_diagnostics.py")))["ANALYSIS"]
