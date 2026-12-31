# sw.sh <name> <here> <arms file>: a held view, all arms in one run (host knob sweep), minimised. SAVE HOUR WEATHER SETTLE CAP REC RECN MOVE
H=$(dirname "$(realpath "$0")"); S=${OUT:-/tmp/mge-sweep}; mkdir -p $S; G=/mnt/c/mgem/morrowind64; W='C:\mgem\morrowind64'; L=$G/mgexes/mgexesHost64.log
[ "$(tasklist.exe | grep -ci 'morrowind.exe\|numidium.exe\|mge[a-z]*host64.exe')" = 0 ] || { echo game running; exit 3; }
[ "$(tasklist.exe | grep -ci 'qrenderdoc.exe')" = 0 ] || { echo 'a RenderDoc replay is open: times would be wrong'; exit 3; }
D="$G/Data Files/MWSE"; C="$D/config/farbench.go"; rm -f "$C.move"; [ -n "$MOVE" ] && : > "$C.move"
mkdir -p "$D/mods/zz_farbench"; cp $H/main.lua "$D/mods/zz_farbench/"; printf '%s\n%s\n%s\n%s\n' "$SAVE" "$2" "${HOUR:-12}" "${WEATHER:-0}" > "$C"; cp $3 $G/knobsweep.arms; : > $G/MWSE.log
id=$(powershell.exe -Command "${RDOC:+\$env:MGE_RDOC='1';} ${KN:+\$env:MGE_HOST_KNOBS='$KN';} \$env:MGE_AUTODISMISS='1'; \$env:MGE_KEEPALIVE='1'; \$env:MGE_MAPTILES='1'; \$env:MGE_NOAI='1'; ${REC:+\$env:MGE_IPC_RECORD='$REC'; \$env:MGE_IPC_RECORD_FRAMES='${RECN:-3000}';} \$env:MGE_KNOB_SWEEP='${SETTLE:-40}'; (Start-Process -PassThru -WindowStyle Minimized -FilePath '$W\\Morrowind.exe' -WorkingDirectory '$W').Id" | tr -d '\r'); echo pid $id; t=$(date +%s)
while [ $(( $(date +%s) - t )) -lt ${CAP:-85} ]; do sleep 0.5; grep -aq 'ALL DONE\|Lua error.*farbench' $G/MWSE.log && break; done
powershell.exe -Command "\$h=(Get-CimInstance Win32_Process -Filter 'ParentProcessId=$id').ProcessId; Stop-Process -Id (@($id)+@(\$h | Where-Object {\$_})) -Force -ErrorAction SilentlyContinue"
rm -f "$D/mods/zz_farbench/main.lua" "$C" "$C.move" $G/knobsweep.arms $G/knobsweep.txt; rmdir "$D/mods/zz_farbench"
grep -a 'farbench\|Lua error' $G/MWSE.log | cut -c1-160; cp $L $S/$1_host.log; grep -a "UNKNOWN\|FAILED\|device removed" $S/$1_host.log | cut -c1-140 | head -5; echo arms $(grep -a -c '^>> \[sweep\] arm' $S/$1_host.log), took $(( $(date +%s) - t )) s
