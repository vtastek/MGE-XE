#!/usr/bin/env bash
# BENCH TOUR: the full takeover on a fixed list of saves, one harness run each, parked (no driver, AI off).
# Per scene: GPU frame (host-measured), MW frame dt, the host's pass split, and the GPU's SM clock / temperature
# / power over the measured window - so a laptop's thermal slowdown can be read out of the numbers
# (Mcyc/frame = gpu ms x MHz / 1000 stays flat when only the clock moved).
#
# Usage: [TOUR_KNOBS=k=v,k=v] forge-bench-tour.sh <outdir> [seconds per scene=75] [save ...]
#   TOUR_KNOBS: extra host knobs for every scene (commas, no spaces), for A/B arms.
#   TOUR_PRESENT: d3d11 (default) = the D3D11 takeover, MGE.ini Render Mode=Takeover (Morrowind's process presents the
#   host's frame, the G-Sync presenter, 12-16); composite = the dev A/B mode (DXVK + Vulkan interop composite).
#   default saves = the TOUR list below. Runs print n/N. Stops if the GPU reaches 89 C.
#   Results: <outdir>/tour.txt (table) + per-scene host/client logs and clock csv.
#
# ⚠ The harness kills every Morrowind: never run this beside a game you want to keep.
set -u
OUT="${1:?outdir}"; shift
DUR="${1:-75}"; [ $# -gt 0 ] && shift
TOUR=(
  ibonarsisguildofmagescommons.ess   # interior hall: GI, many lights
  ibovivectelvannibettersquare.ess   # Vivec canton interior
  ibonarsisarenapit2.ess             # arena pit: NPCs, skinned
  ibobalmoragoodref.ess              # town, day
  ibobalmoranight.ess                # town, night lights
  ibooldebonheartdocksworst.ess      # docks vista (the old worst case)
  iboascadianislesregion.ess         # vegetation, grass
  ibowestgashregion47.ess            # hills
  ibotelbranoraervynawatertest.ess   # coast, water
  ibowildernessmiddleofnowhere.ess   # sea + sky floor
)
[ $# -gt 0 ] && TOUR=("$@")
D=/mnt/c/mgem/morrowind64
R="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$OUT"
N=${#TOUR[@]}
i=0
for save in "${TOUR[@]}"; do
  i=$((i + 1))
  name="${save%.ess}"
  t=$(nvidia-smi.exe --query-gpu=temperature.gpu --format=csv,noheader | awk '{printf "%d", $1+0}')
  echo "[tour] scene $i/$N: $name (GPU ${t} C)"
  if [ "${t:-0}" -ge 89 ]; then echo "[tour] HOT - stopping"; break; fi
  nvidia-smi.exe --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw --format=csv,noheader -l 2 > "$OUT/$name.clk.csv" &
  smi=$!
  # Both arms name their mode in the env, which wins over MGE.ini's Render Mode (main.cpp applyRenderMode).
  hk="${TOUR_KNOBS:-}"
  if [ "${TOUR_PRESENT:-d3d11}" = composite ]; then
    ce="MGE_HOST_UI=0,MGE_D3D11_PRESENT=0,MGE_NOAI=1"
  else
    ce="MGE_HOST_UI=1,MGE_D3D11_PRESENT=1,MGE_NOAI=1"
  fi
  bash "$R/mgeHost64/forge-perf-run.sh" 99999 "$DUR" "$save" "" "$hk" "" "$ce" > "$OUT/$name.run.txt" 2>&1
  kill $smi 2>/dev/null
  cp "$D/mgexes/mgexesHost64.log" "$OUT/$name.host.log"
  cp "$D/mgexes/mgexes.log" "$OUT/$name.cli.log"
done
python3 "$R/mgeHost64/forge-bench-tour.py" "$OUT" | tee "$OUT/tour.txt"
