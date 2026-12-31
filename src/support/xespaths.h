#pragma once

// WHERE MGE XES LIVES (tasks/release-xes.md step 1). Everything of ours is in one folder beside Morrowind.exe, and the distant land
// in one of its own: MGE XE, G7 and Numidium have the old names (mge3, mgeHost64.exe, distantland) and may be installed as well.
// Only d3d8.dll and dinput8.dll stand in the game folder itself. Relative to the game folder, which is the current directory
// of the game and of the host.
#define XES_DIR  "mgexes\\"
#define XES_CORE "mgexes.dll"
#define XES_HOST "mgexesHost64"
#define XES_INI  XES_DIR "MGEXES.ini"
#define XES_DL   "Data Files\\distantland_xes"
// Under Data Files\Textures: material maps made from what the player has installed (mgeBake64 --pbr-convert). A mod's own _paramh comes first.
#define XES_PBR  "mgexes\\pbr"
