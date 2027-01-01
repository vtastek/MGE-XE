#!/bin/bash
# Installs, upgrades and removes in throw-away folders and compares every file: installer/test.sh [game folder to take exe files from]
# (needs installer/build.sh <ver> --test first)
G="${1:-/mnt/c/mgem/morrowind64}"; R="$(cd "$(dirname "$0")/.." && pwd)"; T="$R/bin/installer-work/try"; X="$R/bin/installer-work/test.exe"; bad=0
ok() { if [ "$1" = "$2" ]; then echo "  ok    $3"; else echo "  WRONG $3"; diff <(echo "$1") <(echo "$2") | head -12; bad=1; fi; }
sums() { (cd "$T" && find . -type f ! -path './mgexes/*' ! -path './Data Files/MWSE/mods/mgexes/*' "$@" | sort | tr '\n' '\0' | xargs -0 -r md5sum); }
all() { (cd "$T" && find . \( -type f -o -type d \) ! -path ./mgexes ! -path ./mgexes/MGEXES.ini | sort); }   # the settings are the player's: a silent removal keeps them
run() { (cd "$T" && timeout 100 "$@"); }
remove() { run "$T/mgexes/uninstall.exe" /S; for _ in $(seq 40); do [ -e "$T/mgexes/uninstall.exe" ] || break; sleep 0.5; done; sleep 1; }   # as Windows does it: from a copy
W=$(wslpath -w "$T")
game() { rm -rf "$T"; mkdir -p "$T/Data Files/Textures" "$T/Data Files/MWSE/mods/other"; cp "$G/Morrowind.exe" "$T/"; echo x > "$T/Morrowind.ini"; echo x > "$T/MWSE.dll"
    echo m > "$T/Data Files/Morrowind.esm"; echo t > "$T/Data Files/Textures/tx.dds"; echo l > "$T/Data Files/MWSE/mods/other/main.lua"; }

echo "A folder with MGE XE in it"
game; mkdir -p "$T/mge3" "$T/Data Files/distantland"; echo old8 > "$T/d3d8.dll"; echo oldi > "$T/dinput8.dll"; cp "$G/MGEXEgui.exe" "$T/"; echo ini > "$T/mge3/MGE.ini"; echo v > "$T/Data Files/distantland/version"; echo h > "$T/mgeHost64.exe"
a=$(sums); b=$(all)
run "$X" /S "/D=$W"; echo "  installer said $?"
c=$(sums ! -name 'd3d8.dll' ! -name 'dinput8.dll' ! -name 'MGEXESgui.exe' ! -name 'MGE XES*' ! -path '*mgexes*')
ok "$(echo "$a" | grep -v 'd3d8.dll\|dinput8.dll')" "$c" "no file of the player's changed"
ok "old8 oldi" "$(cat "$T/mgexes/replaced/d3d8.dll" "$T/mgexes/replaced/dinput8.dll" | tr '\n' ' ' | sed 's/ $//')" "the two files moved aside"
ok "$(cd "$R/bin/MSVC-Packaged-Release/Data Files/MWSE/mods/mgexes" && find . -type f | sort)" "$(cd "$T/Data Files/MWSE/mods/mgexes" && find . -type f | sort)" "every mod of the package is there"
ok "$(md5sum < "$R/bin/MSVC-Packaged-Release/d3d8.dll")" "$(md5sum < "$T/d3d8.dll")" "ours in their place"
run "$X" /S "/D=$W"; echo "  installed again: $?"
ok "old8 oldi" "$(cat "$T/mgexes/replaced/"* | tr '\n' ' ' | sed 's/ $//')" "still theirs that is kept"
remove
rm -rf "$T/mgexes/"*.log   # the renderer's log, made by the test of the card: kept like settings
rmdir "$T/mgexes" 2>/dev/null
ok "$a" "$(sums)" "after the uninstall every file is as it was"
ok "$b" "$(all)" "and nothing is left over"

echo "A folder without an extender"
game; a=$(sums); b=$(all)
run "$X" /S "/D=$W"; echo "  installer said $?"
ok "1" "$(ls "$T/MGEXEgui.exe" | wc -l)" "MWSE's version file is there"
echo newer > "$T/d3d8.dll"      # another program installed after us
remove
ok "newer" "$(cat "$T/d3d8.dll")" "a later program's file stays"
rm -f "$T/d3d8.dll" "$T/mgexes/"*.log; rmdir "$T/mgexes" 2>/dev/null
ok "$a" "$(sums)" "every file as it was"; ok "$b" "$(all)" "nothing left over"

echo "Not a game folder"
rm -rf "$T"; mkdir -p "$T"; run "$X" /S "/D=$W"; ok "." "$(all)" "nothing installed"
rm -rf "$T"; [ $bad = 0 ] && echo ALL OK || { echo SOMETHING IS WRONG; exit 1; }
