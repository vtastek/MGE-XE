# Knob sweep: many settings in one minimised game run
`HR=12 bash tools/sweep/rr.sh <save without .ess> ...` runs the arms in `$OUT/rr.arms` (default OUT=/tmp/mge-sweep): one arm per line, knobs separated by
commas, the FIRST line is the base (no row, no picture). Prints the timers per arm (`COLS=Wall,Reflect,...`) and the dumped pictures.
`KN=name=value` sets startup knobs. `simHold=1` freezes water for picture comparison: `cmpb.py <save>` (whole picture), `cmpw.py <log> y0,y1,x0,x1` (a window).
Put the same arm first and last: the difference between those two is the noise.
