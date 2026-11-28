"""Conservative classification of processing failures and bounded retries.

``classifyException`` returns:

* ``"transient"``: a network / remote-I/O failure that can reasonably succeed
  on a later attempt.  Only ``ConnectionResetError``,
  ``ConnectionRefusedError``, ``ConnectionAbortedError`` and ``OSError``s
  (fsspec-xrootd reports XRootD failures as ``OSError``; uproot's own XRootD
  source raises ``TimeoutError``, an ``OSError`` subclass, for status 206)
  whose message contains one of ``TRANSIENT_MARKERS``, taken from the XRootD
  errors seen in the 2026 campaigns.  ``FileNotFoundError`` and
  ``PermissionError`` are never transient;
* ``"deterministic"``: errors that a retry cannot fix (programming,
  configuration, schema, payload and integrity errors: ``KeyError``,
  ``ValueError``, ``TypeError``, ``RuntimeError``, ``ResultIntegrityError``,
  ``FileNotFoundError``, ...);
* ``"unknown"``: everything else, including OSErrors without a known marker
  (e.g. "[FATAL] Invalid address", which persisted over three patch rounds)
  and the executor's bare chunk timeout.  Not retried.

``callWithRetry`` retries only transient failures, at the smallest unit of
work (one chunk, or one file preparation), within the executor's own call;
nothing retries around it, so attempts are not multiplied.  Each attempt
must build its results from scratch (the executors deep-copy the analyzer
and serialize inside the attempt), so a failed attempt contributes nothing.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger("analyzer")

TRANSIENT_MARKERS = (
    "operation expired",
    "socket timeout",
    "socket error",
    "connection reset",
    "connection refused",
    "connection timed out",
    "i/o limit exceeded",
)
RETRY_DELAY = 30.0  # seconds; the n-th retry waits n * RETRY_DELAY

_TRANSIENT_TYPES = (ConnectionResetError, ConnectionRefusedError, ConnectionAbortedError)
_NEVER_TRANSIENT = (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError)
_DETERMINISTIC_TYPES = (
    KeyError, ValueError, TypeError, AttributeError, IndexError, NameError,
    NotImplementedError, ImportError, AssertionError, ZeroDivisionError, RuntimeError,
    FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError,
)


def _chain(exc, limit=8):
    seen = []
    while exc is not None and len(seen) < limit and exc not in seen:
        seen.append(exc)
        exc = exc.__cause__ or exc.__context__
    return seen


def classifyException(exc) -> str:
    chain = _chain(exc)
    for e in chain:
        if isinstance(e, _TRANSIENT_TYPES):
            return "transient"
        if isinstance(e, OSError) and not isinstance(e, _NEVER_TRANSIENT):
            msg = str(e).lower()
            if any(m in msg for m in TRANSIENT_MARKERS):
                return "transient"
    from analyzer.core.exceptions import AnalysisConfigurationError, ResultIntegrityError

    first = chain[0] if chain else exc
    if isinstance(first, (ResultIntegrityError, AnalysisConfigurationError) + _DETERMINISTIC_TYPES) and not (
        isinstance(first, OSError) and not isinstance(first, _NEVER_TRANSIENT)
    ):
        return "deterministic"
    return "unknown"


def callWithRetry(func, retries=0, description="work", sleep=time.sleep):
    """Return ``func()``, retrying transient failures up to ``retries``
    times.  The final exception is re-raised with its number of attempts in
    ``exc.attempts`` (recorded by ``ProcessingFailure.fromException``);
    recovered attempts are only logged."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return func()
        except Exception as e:  # noqa: BLE001 - classified below
            if attempt <= retries and classifyException(e) == "transient":
                wait = RETRY_DELAY * attempt
                logger.warning(
                    f"Transient failure in {description} (attempt {attempt} of {retries + 1}): "
                    f"{type(e).__name__}: {str(e)[:200]}; retrying in {wait:g} s")
                sleep(wait)
                continue
            try:
                e.attempts = attempt
            except AttributeError:  # exceptions without a __dict__
                pass
            raise
