# rr.sh <save>...: run the arms in $OUT/rr.arms on each save (comma-separated knobs per line; the first line is the base: no row, no picture).
# HR=hour  KN=startup knobs  COLS=timer columns
H=$(dirname "$(realpath "$0")"); export OUT=${OUT:-/tmp/mge-sweep}; mkdir -p $OUT; cd $OUT
for s in "$@"; do until ! tasklist.exe | grep -qi 'morrowind.exe\|mge[a-z]*host64'; do sleep 1; done; sleep 1
SAVE=$s HOUR=${HR:-12} SETTLE=${SETTLE:-25} CAP=${CAP:-300} bash $H/sw.sh rr_$s docks rr.arms | tail -1; echo "== $s"; python3 $H/swp.py rr_${s}_host.log ${COLS:-Wall,Reflect,ReflGeo,ReflStatDepth,ReflStatics,Prepass,Cull}; grep -a "hdrdump.mge" rr_${s}_host.log | grep -o "mge_[0-9]*.exr" | tr '\n' ' '; echo; done; echo FIN
