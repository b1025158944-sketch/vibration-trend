# Vibration Trend Classification and Onset Estimation

Classifies a vibration amplitude series into one of five trends and estimates
the onset time of any change. Python 3.13, standard library only.

## Run

`main.py` reads one UTF-8 JSON line from a `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one JSON line to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`), same stem.

Input: `{"timestamps": [...], "values": [...]}` — elapsed days and positive
amplitudes. Output: `{"label": <label>, "onset_time": <number or null>}`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method

All work is in log space, with medians throughout. Inactive periods log low
floor readings (detected as a large gap in the sorted values, confirmed by
time overlap); isolated glitches are removed by a neighbour-median test.
Data sufficiency follows the kit's rules A/B/C. A two-constant mean split
locates the change region; the post-split shape (flat / rising / falling,
from a robust line fit) and the post-onset shape decide the label, and the
onset is estimated with the method that fits the label: a midpoint crossing
for a step, a slope kink for a rise, a sharp jump for a spike. Deterministic
and fast (about 0.5 s on a 30000-reading input).
