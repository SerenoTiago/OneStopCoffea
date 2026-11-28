"""Conservative classification of processing failures and bounded retries (F3).

``classifyException`` returns:

* ``"transient"``: a network / remote-I/O failure that can reasonably succeed
  on a later attempt.  Only ``ConnectionResetError``,
  ``ConnectionRefusedError``, ``ConnectionAbortedError`` and ``OSError``s
  (uproot reports XRootD failures as ``OSError``, or ``TimeoutError`` for
  status 206) whose message contains one of ``TRANSIENT_MARKERS``, taken from
  the XRootD errors seen in the 2026-11 campaigns.  ``FileNotFoundError`` and
  ``PermissionError`` are never transient;
* ``"deterministic"``: errors that a retry cannot fix (programming,
  configuration, schema, payload and integrity errors: ``KeyError``,
  ``ValueError``, ``TypeError``, ``RuntimeError``, ``ResultIntegrityError``,
  ``FileNotFoundError``, ...);
* ``"unknown"``: everything else, including OSErrors without a known marker
  (e.g. "[FATAL] Invalid address", which persisted over three patch rounds)
  and the executor's chunk timeout.  Not retried.

``RetryPolicy`` retries only transient failures, at the smallest unit of
work (one chunk, or one file preparation), within the executor's own call;
nothing retries around it, so attempts are not multiplied.
"""

from __future__ import annotations

import logging
import time

from attrs import define, field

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


@define
class RetryPolicy:
    """``max_retries`` additional attempts for transient failures; the n-th
    retry waits ``delay * n`` seconds."""

    max_retries: int = 0
    delay: float = 10.0

    def __attrs_post_init__(self):
        if self.max_retries < 0 or self.delay < 0:
            raise ValueError("max_retries and delay must be non-negative")


@define
class AttemptRecord:
    """A failed attempt that was retried (picklable)."""

    attempt: int
    exception_type: str
    message: str
    classification: str


@define
class RetryOutcome:
    value: object = None
    exception: BaseException | None = None
    classification: str | None = None
    attempts: int = 1
    retried: list[AttemptRecord] = field(factory=list)


def callWithRetry(func, policy: RetryPolicy | None, description="work", sleep=time.sleep) -> RetryOutcome:
    """Call ``func()``; retry transient failures within ``policy``.  Never
    raises: the final exception (if any) and its classification are in the
    outcome, with the earlier failed attempts.  A failed attempt returns
    nothing, so it cannot contribute to results."""
    policy = policy or RetryPolicy()
    retried = []
    attempt = 0
    while True:
        attempt += 1
        try:
            return RetryOutcome(value=func(), attempts=attempt, retried=retried)
        except Exception as e:  # noqa: BLE001 - classified below
            cls = classifyException(e)
            if cls == "transient" and attempt <= policy.max_retries:
                retried.append(AttemptRecord(attempt, type(e).__name__, str(e)[:500], cls))
                wait = policy.delay * attempt
                logger.warning(
                    f"Transient failure in {description} (attempt {attempt} of "
                    f"{policy.max_retries + 1}): {type(e).__name__}: {str(e)[:200]}; retrying in {wait:g} s"
                )
                sleep(wait)
                continue
            return RetryOutcome(exception=e, classification=cls, attempts=attempt, retried=retried)
