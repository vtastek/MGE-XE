# Completes and checks bin\MSVC-Packaged-Release, the MGE XES package, after the solution (RELEASE project) was built into it and
# the shaders were compiled. Used by .github\workflows\release.yml and by hand. Nothing in the package may have a name that
# another program or the game uses, but for the two hooks (d3d8.dll, dinput8.dll), which the installer swaps in with consent.
param([string]$Root = (Split-Path $PSScriptRoot -Parent))
$ErrorActionPreference = 'Stop'
Set-Location $Root
$pkg = 'bin\MSVC-Packaged-Release'; $own = "$pkg\mgexes"
$tp  = '3rdparty\The-Forge\Common_3\Graphics\ThirdParty\OpenSource'
if (-not (Test-Path "$own\mgexes.dll")) { throw "no package at $pkg - build the solution first" }

$hostExe = 'bin\MSVC-Release-Fast-NoDlss\mgexesHost64.exe'                              # without D3D12 validation and without NVIDIA's code
if (-not (Test-Path $hostExe)) { throw "no $hostExe - build mgeHost64.vcxproj with /p:Configuration=Release-Fast /p:NoDlss=1" }
if ([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes("$PWD\$hostExe")).Contains('NVSDK_NGX')) { throw "$hostExe holds NVIDIA's DLSS library" }
Copy-Item $hostExe $own -Force
Copy-Item bin\MSVC-Release\mgeBake64.exe $own -Force
Copy-Item "$tp\Direct3d12Agility\bin\x64\D3D12Core.dll"        $own -Force          # beside the exe (D3D12SDKPath = "")
Copy-Item "$tp\DirectXShaderCompiler\bin\x64\dxcompiler.dll"   $own -Force
Copy-Item "$tp\DirectXShaderCompiler\bin\x64\dxil.dll"         $own -Force
Copy-Item "$tp\ags\ags_lib\lib\amd_ags_x64.dll"                $own -Force
Copy-Item "$tp\winpixeventruntime\bin\WinPixEventRuntime.dll"  $own -Force
Copy-Item '3rdparty\The-Forge\Examples_3\Unit_Tests\src\01_Transformations\GPUCfg\gpu.cfg' $own -Force
Copy-Item '3rdparty\The-Forge\Common_3\OS\Windows\pc_gpu.data' "$own\gpu.data" -Force
New-Item -ItemType Directory -Force "$own\DIRECT3D12", "$own\fonts" | Out-Null
Copy-Item mgeHost64\shaders\bin\DIRECT3D12\* "$own\DIRECT3D12" -Force
Copy-Item mgeHost64\fonts\* "$own\fonts" -Force
Copy-Item mgeHost64\shaders\loadscreen.hlsl "$own\loadscreens" -Force
Copy-Item license.txt "$own\license.txt" -Force
Copy-Item THIRD-PARTY-NOTICES.md "$own\third-party-notices.txt" -Force

$need = 'd3d8.dll', 'dinput8.dll', 'MGEXESgui.exe', 'MGE XES Readme.txt', 'mgexes\mgexes.dll', 'mgexes\mgexesHost64.exe', 'mgexes\mgeBake64.exe',
        'mgexes\MGEfuncs.dll', 'mgexes\SlimDX.dll', 'mgexes\d3d9_dxvk.dll', 'mgexes\compat\MGEXEgui.exe', 'mgexes\compat\MWSE-Update.exe',
        'mgexes\compat\Newtonsoft.Json.dll', 'mgexes\English.lng', 'mgexes\license.txt', 'mgexes\third-party-notices.txt', 'mgexes\DIRECT3D12\opaque.frag', 'mgexes\DIRECT3D12\bolt.vert',
        'mgexes\fonts\ComicRelief.ttf', 'mgexes\shaders\core', 'mgexes\loadscreens\pen.txt', 'mgexes\loadscreens\loadscreen.hlsl', 'Data Files\MWSE\mods\mgexes\options\main.lua'
$missing = $need | Where-Object { -not (Test-Path "$pkg\$_") }
if ($missing) { throw "missing: $($missing -join ', ')" }

# In the game folder and in Data Files only what is ours by name.
$rootOk = 'd3d8.dll', 'dinput8.dll', 'MGEXESgui.exe', 'MGE XES Readme.txt', 'mgexes', 'Data Files'
$bad = Get-ChildItem $pkg | Where-Object { $rootOk -notcontains $_.Name } | ForEach-Object Name
$bad += Get-ChildItem "$pkg\Data Files" -Recurse -File | ForEach-Object { $_.FullName.Substring((Resolve-Path "$pkg\Data Files").Path.Length + 1) } |
        Where-Object { $_ -notmatch '^(MWSE\\mods|Textures|Fonts)\\mgexes\\' -and $_ -notmatch '^MGE XES [^\\]*-metadata\.toml$' }
$bad += Get-ChildItem $own | Where-Object { $_.Name -match '\.(ini|log|bmp)$|verbose_log|fslwatch|nvngx|SDKLayers' } | ForEach-Object Name
if ($bad) { throw "must not be in the package (a stale one? delete $pkg first): $($bad -join ', ')" }
if ((Get-Item "$pkg\d3d8.dll").Length -gt 100KB) { throw 'd3d8.dll is not the small one' }
$files = Get-ChildItem $pkg -Recurse -File
'package OK: {0} files, {1:N0} MB' -f $files.Count, (($files | Measure-Object Length -Sum).Sum / 1MB)
