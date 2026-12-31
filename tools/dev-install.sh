#!/bin/bash
# The dev install's MGE XES folder (src/support/xespaths.h) out of the old layout: run once. Copies; the big folders are junctions
# onto the old ones (distantland, vistas, loadscreens, hdrdump, film), so nothing of the old layout is moved or lost.
set -e
G=${1:-/mnt/c/mgem/morrowind64}; W=$(wslpath -w "$G"); X=$G/mgexes
[ "$(tasklist.exe | grep -ci 'morrowind.exe\|mgehost64.exe\|mgexeshost64')" = 0 ] || { echo game running; exit 3; }
mkdir -p "$X"
for f in D3D12Core.dll d3d12SDKLayers.dll dxcompiler.dll dxil.dll amd_ags_x64.dll WinPixEventRuntime.dll d3d9_dxvk.dll nvngx_dlss.dll \
         gpu.cfg gpu.data mgeHostPanel.ini mgeHostPresets.ini; do [ -e "$G/$f" ] && [ ! -e "$X/$f" ] && cp "$G/$f" "$X/$f"; done
[ -e "$X/MGEXES.ini" ] || cp "$G/mge3/MGE.ini" "$X/MGEXES.ini"
for d in DIRECT3D12 fonts; do mkdir -p "$X/$d"; rsync -a --inplace "$G/$d/" "$X/$d/"; done
mkdir -p "$X/shaders" "$X/textures"; R=$(cd "$(dirname "$0")/.." && pwd)
rsync -a --inplace "$R/assets/mgexes/shaders/" "$X/shaders/"; rsync -a --inplace "$R/assets/mgexes/textures/" "$X/textures/"
for f in lastload.txt lastvista.txt loadtimes.txt sametextures.txt MGEfuncs.dll; do [ -e "$G/mge3/$f" ] && [ ! -e "$X/$f" ] && cp "$G/mge3/$f" "$X/$f"; done
: > "$X/verbose_log.txt"
j() { [ -e "$1" ] || cmd.exe /c mklink /J "$(wslpath -w "$(dirname "$1")")\\$(basename "$1")" "$(wslpath -w "$2")" | tr -d '\r'; }
cd /mnt/c
for d in vistas loadscreens film; do [ -e "$G/mge3/$d" ] && j "$X/$d" "$(readlink -f "$G/mge3/$d")"; done
[ -e "$G/Data Files/distantland" ] && j "$G/Data Files/distantland_xes" "$G/Data Files/distantland"
[ -e "$G/hdrdump" ] && j "$X/hdrdump" "$(readlink -f "$G/hdrdump")"
[ -e "$G/d3d8_mgecore.dll.bak" ] || cp "$G/d3d8.dll" "$G/d3d8_mgecore.dll.bak"
echo ready
