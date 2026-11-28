"""Half-open entry-range ``[start, stop)`` accounting shared by the run
summary (``analyzer.core.run_report``), the result-level completeness check
(``analyzer.core.completeness``) and the merge-time overlap check
(``ResultGroup.checkOk``)."""

from __future__ import annotations


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def subtract(intervals, remove):
    remove = merge(remove)
    out = []
    for a, b in merge(intervals):
        cur = a
        for c, d in remove:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
        if cur < b:
            out.append((cur, b))
    return out


def length(intervals):
    return sum(b - a for a, b in merge(intervals))


def overlappingPairs(intervals):
    """Pairs of ranges that overlap; an identical range listed twice (a
    duplicate) is an overlapping pair."""
    s = sorted(tuple(x) for x in intervals)
    pairs = []
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if s[j][0] >= s[i][1]:
                break
            pairs.append((s[i], s[j]))
    return pairs


def coverage(processed, intended):
    """``(done, outside, missing)`` of the processed ranges against the
    intended ones: covered intended entries, processed entries outside the
    intended ranges, intended entries not processed."""
    outside = subtract(processed, intended)
    done = subtract(processed, outside)
    return done, outside, subtract(intended, done)
