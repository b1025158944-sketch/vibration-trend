#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log space, medians everywhere so a few bad readings cannot
move the answer):
  1. Split low inactive ("floor") readings from active readings: in log space
     look for a large gap in the low end of the value distribution, and only
     treat the low side as floor when its readings overlap in time with the
     high side (interleaved or inside the active span). A low side that sits
     purely before the high side is a change, not a floor.
  2. For the data-sufficiency rules, "active" also means clearly above the
     idle level: a reading counts only if it exceeds 10% of the 60th
     percentile of all values. A series that was idle until the last few
     days therefore fails rule B however many floor readings it logged.
  3. Flag isolated sensor glitches (a reading far from both its predecessors
     and its successors). Glitches still count as active readings for the
     sufficiency rules, but never feed the level estimates.
  4. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data whatever the shape.
  5. Find the change region with a two-constant split of the smoothed level
     (the split that maximises the pre/post level difference). The shape of
     the post-split segment says what the change is: flat means a step
     (onset = the sharpest level jump near the split), rising means a
     sustained rise, falling means a spike. A rise or spike onset is the
     slope kink where the rise begins, found with an asymmetric contrast
     window so a kink before the change cannot borrow the change's level.
  6. Classify the post-onset shape: a late level back near the baseline
     after a clear elevation is a spike_recovery; a late level still high
     and still climbing is a sustained_rise; a late level high and flat is a
     step_stable. A departure whose post-onset data is too short to confirm
     (rule C) is insufficient_data. Recurring operating levels (the level
     going up, down and up again) are no_change.

Deterministic: no randomness, no wall clock, fixed iteration order.
Standard library only.
"""

import json
import math
import os
import sys

# --- tunables (log-space, so they are scale free) ---------------------------
GAP_MIN = math.log(1.4)      # smallest log gap that can split floor / active
FLOOR_MIN_COUNT = 3          # a floor cluster needs at least this many readings
CHANGE_MIN = 0.15            # log elevation that counts as a real change (~16%)
SPIKE_MIN = 0.40             # log elevation that counts as a spike (~49%)
RECOVER_FRAC = 0.60          # fraction of the elevation that must be given back
STILL_RISING = 0.18          # log rise across the post-onset span -> sustained
GLITCH_DEV = 0.90            # log deviation from both neighbours -> glitch
CROSS_FRAC = 0.12            # fraction of the total rise at which onset sits
KINK_WIN = 4                 # bins on each side when fitting the kink slopes


def median(xs):
    """Median of a non-empty list of numbers."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mad(xs, centre):
    """Median absolute deviation of xs around centre."""
    return median([abs(x - centre) for x in xs])


def smooth_levels(logv, width=5):
    """Centred running median of the log values (width readings)."""
    n = len(logv)
    half = width // 2
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(logv[lo:hi]))
    return out


def detect_floor(t, logv):
    """Return a boolean list: True where the reading is a low floor reading.

    A floor is a low cluster separated from the rest by a large log gap,
    whose readings overlap in time with the higher readings.  A low cluster
    that sits entirely before the higher readings is a baseline change,
    not a floor.
    """
    n = len(t)
    floor = [False] * n
    if n < 6:
        return floor
    order = sorted(range(n), key=lambda i: logv[i])
    svals = [logv[i] for i in order]
    best = None  # (gap, split_index_in_sorted_order)
    for k in range(FLOOR_MIN_COUNT - 1, n - 1):
        low_count = k + 1
        if low_count > int(0.6 * n):
            break
        gap = svals[k + 1] - svals[k]
        if gap >= GAP_MIN and (best is None or gap > best[0]):
            best = (gap, k)
    if best is None:
        return floor
    gap, k = best
    low_idx = order[:k + 1]
    high_idx = order[k + 1:]
    t_lo = [t[i] for i in low_idx]
    t_hi = [t[i] for i in high_idx]
    lo_min, lo_max = min(t_lo), max(t_lo)
    hi_min, hi_max = min(t_hi), max(t_hi)
    overlap = min(lo_max, hi_max) - max(lo_min, hi_min)
    span = max(hi_max, lo_max) - min(hi_min, lo_min)
    inside = sum(1 for x in t_lo if hi_min < x < hi_max)
    if inside >= 2 or (span > 0 and overlap > 0.25 * span):
        for i in low_idx:
            floor[i] = True
    return floor


def detect_glitches(logv, width=3):
    """Isolated readings far from both their predecessors and successors."""
    n = len(logv)
    glitch = [False] * n
    if n < 5:
        return glitch
    for i in range(n):
        before = logv[max(0, i - width):i]
        after = logv[i + 1:i + 1 + width]
        if not before or not after:
            continue
        bm = median(before)
        am = median(after)
        d1 = logv[i] - bm
        d2 = logv[i] - am
        if d1 > GLITCH_DEV and d2 > GLITCH_DEV:
            glitch[i] = True
        elif d1 < -GLITCH_DEV and d2 < -GLITCH_DEV:
            glitch[i] = True
    return glitch


def _line_slope(xs, ys):
    """Least-squares slope of ys against xs (len >= 2)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    if den <= 0.0:
        return 0.0
    return num / den


def mean_split(lt, sm):
    """Split index maximising the pre/post mean level difference.

    Uses prefix sums, so O(n).  Only splits with at least 6 readings
    before spanning 10 days and 7 after spanning 14 days are allowed.
    Returns (contrast, split_index) or (0.0, None).
    """
    n = len(lt)
    if n < 13:
        return 0.0, None
    pref = [0.0]
    for y in sm:
        pref.append(pref[-1] + y)
    best_c = 0.0
    best_k = None
    for k in range(6, n - 6):
        if lt[k - 1] - lt[0] < 10.0:
            continue
        if lt[-1] - lt[k] < 14.0:
            continue
        pre = pref[k] / k
        post = (pref[n] - pref[k]) / (n - k)
        c = post - pre
        if best_k is None or c > best_c:
            best_c = c
            best_k = k
    return best_c, best_k


def find_kink(lt, sm, upto=None):
    """Onset time from the slope kink of the smoothed log-level.

    Bins the series, fits a line to the bins just before and just after
    each candidate bin, and scores the slope jump together with the level
    contrast over an asymmetric window: the level 1-4 days after the kink
    against the level 2-25 days before it.  The after-window is short so
    a kink just before the real change cannot borrow that change's level.
    Only bins at or before `upto` (a time) are considered.  Returns None
    when no bin shows a real kink.
    """
    m = len(lt)
    if m < 12:
        return None
    span = lt[-1] - lt[0]
    if span <= 0:
        return None
    nb = int(span / 2.0) + 1
    if nb > 90:
        nb = 90
    if nb < 8:
        nb = 8
    width = span / nb
    bins = [[] for _ in range(nb)]
    for i in range(m):
        b = int((lt[i] - lt[0]) / width)
        if b >= nb:
            b = nb - 1
        bins[b].append(sm[i])
    bt = []
    bl = []
    for b in range(nb):
        if bins[b]:
            bt.append(lt[0] + (b + 0.5) * width)
            bl.append(median(bins[b]))
    nb = len(bt)
    if nb < 8:
        return None
    diffs = []
    for k in range(KINK_WIN, nb - KINK_WIN):
        if upto is not None and bt[k] > upto:
            continue
        sb = _line_slope(bt[k - KINK_WIN:k + 1], bl[k - KINK_WIN:k + 1])
        sa = _line_slope(bt[k:k + KINK_WIN + 1], bl[k:k + KINK_WIN + 1])
        diffs.append((k, sa - sb))
    if not diffs:
        return None
    vals = [d for _, d in diffs]
    noise = mad(vals, median(vals))
    thresh = max(0.0015, 2.0 * noise)
    cands = []
    for k, d in diffs:
        if d < thresh:
            continue
        t0 = bt[k]
        after = [bl[j] for j in range(nb) if 1.0 <= bt[j] - t0 <= 4.0]
        before = [bl[j] for j in range(nb) if 2.0 <= t0 - bt[j] <= 25.0]
        if len(after) < 1 or len(before) < 2:
            continue
        contrast = median(after) - median(before)
        if contrast < 0.03:
            continue
        cands.append((k, d, contrast))
    if not cands:
        return None
    # Contrast is only a gate: it grows monotonically through a rise, so
    # scoring by it would always pick a late bin.  Rank by the slope
    # jump, which is largest where the rise begins (the slope before is
    # the baseline, the slope after is the rise), and take the earliest
    # bin within 10% of that maximum.
    max_d = max(d for _, d, _ in cands)
    for k, d, c in cands:
        if d >= 0.9 * max_d:
            return bt[k]
    return bt[cands[0][0]]


def exact_jump(lt, sm, centre_i, radius=7, min_jump=0.05):
    """Onset from the sharpest adjacent jump of the smoothed level near
    a split index: the midpoint between the two readings around it."""
    lo = max(0, centre_i - radius)
    hi = min(len(lt) - 2, centre_i + radius)
    if hi < lo:
        return None
    best_j = None
    best_d = 0.0
    for j in range(lo, hi + 1):
        d = sm[j + 1] - sm[j]
        if d > best_d:
            best_d = d
            best_j = j
    if best_j is None or best_d < min_jump:
        return None
    return 0.5 * (lt[best_j] + lt[best_j + 1])


def robust_rise(times, levels, skip_frac=0.25):
    """Total rise across a segment from a robust line fit: bin the levels,
    take each bin's median, fit a least-squares line, and return
    slope * (last bin time - first bin time).  Skips the first
    `skip_frac` of the span, where a finite ramp right after the onset
    lives, so a stepped ramp does not read as a continuing rise.  A step
    has slope ~0; a decelerating rise still has a positive average
    slope, where a two-window median difference would miss it; and the
    fit averages out plateau noise that can make two windows differ."""
    n = len(times)
    if n < 4:
        return 0.0
    span0 = times[-1] - times[0]
    if span0 <= 0:
        return 0.0
    cut = times[0] + skip_frac * span0
    pts = [(times[i], levels[i]) for i in range(n) if times[i] >= cut]
    if len(pts) < 4:
        pts = [(times[i], levels[i]) for i in range(n)]
    times = [p[0] for p in pts]
    levels = [p[1] for p in pts]
    n = len(times)
    nb = 8 if n >= 16 else 4
    span = times[-1] - times[0]
    if span <= 0:
        return 0.0
    width = span / nb
    bins = [[] for _ in range(nb)]
    for i in range(n):
        b = int((times[i] - times[0]) / width)
        if b >= nb:
            b = nb - 1
        bins[b].append(levels[i])
    bt = []
    bl = []
    for b in range(nb):
        if bins[b]:
            bt.append(times[0] + (b + 0.5) * width)
            bl.append(median(bins[b]))
    if len(bt) < 2:
        return 0.0
    slope = _line_slope(bt, bl)
    return slope * (bt[-1] - bt[0])


def first_crossing(lt, sm, baseline, target):
    """First time the smoothed level rises past `target` and stays past it:
    the median of the next 10 days must also be past it, so a brief
    transient does not count.  Returns None when it never does."""
    n = len(lt)
    for i in range(n):
        if sm[i] <= target:
            continue
        nxt = [sm[j] for j in range(i, n) if lt[j] - lt[i] <= 10.0]
        if nxt and median(nxt) > target:
            if i == 0:
                return lt[0]
            return 0.5 * (lt[i - 1] + lt[i])
    return None


def onset_for_label(label, lt, sm, sm9, early, late, peak9, split_k):
    """Onset with the method that fits the label, so the onset and the
    label never come from different shape assumptions."""
    if label == "step_stable":
        target = early + 0.5 * (late - early)
        onset = first_crossing(lt, sm, early, target)
        if onset is None:
            onset = exact_jump(lt, sm, split_k)
        if onset is None:
            onset = lt[split_k]
        return onset
    if label == "sustained_rise":
        onset = find_kink(lt, sm, upto=lt[split_k])
        if onset is None:
            target = early + CROSS_FRAC * (late - early)
            onset = first_crossing(lt, sm, early, target)
        return onset
    if label == "spike_recovery":
        onset = exact_jump(lt, sm, split_k, min_jump=0.15)
        if onset is None:
            onset = find_kink(lt, sm, upto=lt[split_k])
        if onset is None:
            target = early + 0.25 * (peak9 - early)
            onset = first_crossing(lt, sm, early, target)
        return onset
    return None


def classify(t, v):
    """Return (label, onset_time_or_None)."""
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    logv = [math.log(x) if x > 0 else -30.0 for x in v]

    # --- data sufficiency (rules A/B) on the "clearly active" readings ---
    svals = sorted(v)
    p60 = svals[int(0.6 * (n - 1))]
    cnt = [i for i in range(n) if v[i] > 0.1 * p60]
    if len(cnt) < 15:
        return "insufficient_data", None
    if t[cnt[-1]] - t[cnt[0]] < 14.0:
        return "insufficient_data", None

    floor = detect_floor(t, logv)
    glitch = detect_glitches(logv)
    lvl_idx = [i for i in range(n) if not floor[i] and not glitch[i]]
    if len(lvl_idx) < 15:
        lvl_idx = [i for i in range(n) if not floor[i]]
    if len(lvl_idx) < 6:
        return "insufficient_data", None
    lt = [t[i] for i in lvl_idx]
    lv = [logv[i] for i in lvl_idx]
    m = len(lt)
    sm = smooth_levels(lv, width=5)
    sm9 = smooth_levels(lv, width=9)

    k_base = max(6, m // 4)
    early = median(lv[:k_base])
    late = median(lv[-k_base:])
    peak9 = max(sm9)
    peak9_i = sm9.index(peak9)

    # --- the change region: two-constant split of the smoothed level ----
    contrast, split_k = mean_split(lt, sm)
    if split_k is None or contrast < CHANGE_MIN:
        # no persistent change; a spike is the only remaining change
        if peak9 - early >= SPIKE_MIN:
            target = early + CROSS_FRAC * (peak9 - early)
            onset = first_crossing(lt, sm, early, target)
            if onset is not None:
                return _finish(lt, lv, sm, early, onset, t, floor)
        return "no_change", None

    # shape of the post-split segment: flat / rising / falling, from a
    # robust line fit over the whole post-split span (see robust_rise)
    rise = robust_rise(lt[split_k:], sm[split_k:])

    onset = None
    if -STILL_RISING <= rise <= STILL_RISING:
        onset = onset_for_label("step_stable", lt, sm, sm9, early, late,
                                peak9, split_k)
    elif rise > STILL_RISING:
        onset = onset_for_label("sustained_rise", lt, sm, sm9, early, late,
                                peak9, split_k)
    else:
        onset = onset_for_label("spike_recovery", lt, sm, sm9, early, late,
                                peak9, split_k)
    if onset is None:
        return "no_change", None

    label, onset_out = _finish(lt, lv, sm, early, onset, t, floor)
    if label in ("step_stable", "sustained_rise", "spike_recovery"):
        # the label may have been re-decided by _finish; recompute the
        # onset with the method that fits the final label, and keep the
        # refined onset only if the label stays the same
        onset2 = onset_for_label(label, lt, sm, sm9, early, late, peak9,
                                 split_k)
        if onset2 is not None and abs(onset2 - onset) > 0.01:
            label2, onset_out2 = _finish(lt, lv, sm, early, onset2, t, floor)
            if label2 == label:
                return label2, onset_out2
    return label, onset_out


def _finish(lt, lv, sm, early, onset, t, floor):
    """Confirmation and classification once an onset is in hand."""
    n = len(t)
    m = len(lt)
    k_base = max(6, m // 4)
    pre_idx = [i for i in range(m) if lt[i] < onset]
    pre = median([lv[i] for i in pre_idx]) if len(pre_idx) >= 6 else early

    # --- confirmation: enough readings on both sides of the onset --------
    act_idx = [i for i in range(n) if not floor[i]]
    n_pre = len([i for i in act_idx if t[i] < onset])
    pre_span = onset - t[act_idx[0]] if n_pre else 0.0
    post_act = [i for i in act_idx if t[i] >= onset]
    n_post = len(post_act)
    post_span = (t[act_idx[-1]] - onset) if n_post else 0.0
    if n_pre < 6 or pre_span < 10.0 or n_post < 7 or post_span < 14.0:
        return "insufficient_data", None

    # --- shape of the post-onset segment -----------------------------------
    post_sm = [sm[i] for i in range(m) if lt[i] >= onset]
    late_lv = median(lv[-k_base:])
    peak_val = max(sm)

    # elevation episodes: how many times the level rises clearly above the
    # baseline and comes back down again (recurring operating levels).
    hi = pre + SPIKE_MIN
    lo_thr = pre + 0.10
    episodes = 0
    above = False
    for s in sm:
        if not above and s > hi:
            above = True
            episodes += 1
        elif above and s < lo_thr:
            above = False
    if episodes >= 2:
        return "no_change", None

    # spike: clear elevation, then a return most of the way to baseline.
    if peak_val - pre >= SPIKE_MIN:
        recovered = ((peak_val - late_lv) / (peak_val - pre)
                     if peak_val > pre else 0.0)
        elev = [i for i in range(m) if sm[i] > pre + 0.30]
        elev_days = (lt[elev[-1]] - lt[elev[0]]) if len(elev) >= 2 else 0.0
        if (recovered >= RECOVER_FRAC and len(elev) >= 3
                and elev_days >= 2.0):
            return "spike_recovery", round(onset, 4)

    if late_lv - pre < CHANGE_MIN:
        if peak_val - pre >= SPIKE_MIN:
            return "spike_recovery", round(onset, 4)
        return "no_change", None

    # still climbing across the post-onset span?  A robust line fit over
    # the whole post-onset span (see robust_rise): a step has slope ~0,
    # a decelerating rise still has a positive average slope.
    post_lt = [lt[i] for i in range(m) if lt[i] >= onset]
    rise = robust_rise(post_lt, post_sm)
    if rise >= STILL_RISING:
        return "sustained_rise", round(onset, 4)
    return "step_stable", round(onset, 4)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        label = "no_change"
        onset = None
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            ts = data["timestamps"]
            vs = data["values"]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
