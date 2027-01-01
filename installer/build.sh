#!/bin/bash
# Builds the release archives from bin/MSVC-Packaged-Release (completed and checked by tools/package.ps1):
#   bin/release/MGE XES <ver> installer.exe      finds Morrowind, asks, moves other extenders' files aside (installer/mgexes.nsi)
#   bin/release/MGE XES <ver> manual.7z          the package as it is
#
# usage: installer/build.sh <version> [--test]
#   --test builds only bin/installer-work/test.exe: no administrator rights, no registry, no runtimes (installer/test.sh)
set -euo pipefail

VER="${1:?usage: build.sh <version> [--test]}"; TEST="${2:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
REDIST="$REPO/../buildtools/redist"
MAKENSIS="$REPO/../buildtools/nsis-3.10/makensis.exe"
SEVENZIP="/mnt/c/Program Files/7-Zip/7z.exe"
PKG="$REPO/bin/MSVC-Packaged-Release"
OUT="$REPO/bin/release"
WORK="$REPO/bin/installer-work"

[ -f "$PKG/mgexes/mgexesHost64.exe" ] || { echo "no package at $PKG"; exit 1; }
rm -rf "$WORK"
mkdir -p "$WORK" "$OUT"

# What the uninstaller deletes: every file of ours in our own folders, then the folders, deepest first, if they are empty.
# (The files in the game folder itself are handled one by one in the script.)
{
    (cd "$PKG" && find mgexes "Data Files" -type f | sort) | while IFS= read -r f; do
        printf 'Delete "$INSTDIR\\%s"\n' "${f//\//\\}"
    done
    (cd "$PKG" && find mgexes "Data Files" -mindepth 1 -type d | awk '{ print length($0) "\t" $0 }' | sort -rn | cut -f2-) \
    | while IFS= read -r d; do
        printf 'RMDir "$INSTDIR\\%s"\n' "${d//\//\\}"
    done
} > "$WORK/uninst_files.nsh"

# The mods have a tick box each in the script: one that is in the package and not there would be left out without a word.
for m in "$PKG/Data Files/MWSE/mods/mgexes/"*/; do
    grep -q "MOD_FILES \"$(basename "$m")\"" "$REPO/installer/mgexes.nsi" || { echo "installer/mgexes.nsi does not install the mod $(basename "$m")"; exit 1; }
done

EXE="MGE XES $VER installer.exe"; ARGS=()
[ "$TEST" = --test ] && { EXE=test.exe; ARGS=("-DTESTUSER"); }
"$MAKENSIS" -V2 -INPUTCHARSET UTF8 "${ARGS[@]}" \
    "-DVERSION=$VER" \
    "-DPKGDIR=$(wslpath -w "$PKG")" \
    "-DREDISTDIR=$(wslpath -w "$REDIST" 2>/dev/null || echo none)" \
    "-DLICENSEFILE=$(wslpath -w "$REPO/license.txt")" \
    "-DUNINST_LIST=$(wslpath -w "$WORK/uninst_files.nsh")" \
    "-DOUTFILE=$(wslpath -w "$WORK")\\$EXE" \
    "$(wslpath -w "$REPO/installer/mgexes.nsi")"
[ "$TEST" = --test ] && { ls -la "$WORK/$EXE"; exit 0; }

mv "$WORK/$EXE" "$OUT/"
MANUAL="$OUT/MGE XES $VER manual.7z"
rm -f "$MANUAL"
(cd "$PKG" && "$SEVENZIP" a -t7z -mx=9 -ms=on "$(wslpath -w "$MANUAL")" '*' >/dev/null)
"$SEVENZIP" t "$(wslpath -w "$MANUAL")" >/dev/null
ls -la "$OUT"
