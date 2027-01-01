; MGE XES installer (NSIS 3, Unicode). Built by installer/build.sh, which passes:
;   VERSION, OUTFILE, LICENSEFILE
;   PKGDIR      the package (bin\MSVC-Packaged-Release, completed by tools\package.ps1)
;   REDISTDIR   what installer/fetch-redist.sh fetched
;   UNINST_LIST the generated list of our files (all in folders of our own)
;   TESTUSER    no administrator rights and no registry: for tests in a copied folder
;
; THE RULE: no file that we did not install is changed or lost. Only two names are shared with other programs, d3d8.dll and
; dinput8.dll. What was there is moved to mgexes\replaced, after asking, and the uninstaller moves it back. mgexes\own keeps a copy
; of what we put there, so that it can be told from a file another program put there later, which is then left alone.

Unicode true
SetCompressor /SOLID lzma
!ifdef TESTUSER
  RequestExecutionLevel user
!else
  RequestExecutionLevel admin
!endif

!include "MUI2.nsh"
!include "x64.nsh"
!include "LogicLib.nsh"
!include "WinVer.nsh"
!include "Sections.nsh"

Name "MGE XES ${VERSION}"
OutFile "${OUTFILE}"
BrandingText "MGE XES ${VERSION}"
; (The backslash at the end: without it "Morrowind" is added to the folder somebody picks with Browse.)
InstallDir "$PROGRAMFILES32\Steam\steamapps\common\Morrowind\"

!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\MGE XES"
!define OTHER_URL "https://www.nexusmods.com/morrowind/mods/41102"

Var Other      ; whose d3d8.dll / dinput8.dll is there ("" = none, or ours)
Var Hook

!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_SMALLDESC
!define MUI_WELCOMEPAGE_TEXT "This installs MGE XES ${VERSION} into your Morrowind folder. It is a beta.$\r$\n$\r$\nNo file of yours is changed. If another graphics extender is there (MGE XE, for example), its two files are moved aside, and come back when you uninstall MGE XES.$\r$\n$\r$\nIt needs Windows 10 or 11 and a DirectX 12 graphics card: GTX 1660, RTX 2060, RX 5600 or better.$\r$\n$\r$\nPlease close Morrowind first."
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${LICENSEFILE}"
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE CheckFolder
!define MUI_DIRECTORYPAGE_TEXT_TOP "Select your Morrowind folder: the one with Morrowind.exe in it."
!insertmacro MUI_PAGE_DIRECTORY
!define MUI_PAGE_CUSTOMFUNCTION_PRE WantMWSE
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TEXT "MGE XES is installed.$\r$\n$\r$\nBefore you play, open MGEXESgui.exe in your Morrowind folder and make the distant land.$\r$\n$\r$\nThe first start of the game takes about a minute longer, while your graphics driver prepares."
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION OpenGui
!define MUI_FINISHPAGE_RUN_TEXT "Open MGEXESgui now"
!insertmacro MUI_PAGE_FINISH

!define MUI_UNCONFIRMPAGE_TEXT_TOP "MGE XES is removed, and the files it moved aside come back."
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function OpenGui
  SetOutPath "$INSTDIR"
  Exec '"$INSTDIR\MGEXESgui.exe"'
FunctionEnd

; Are the files $R0 and $R1 the same? $R2 = 0 if so. (macro: used by the installer and the uninstaller)
!macro SAME un
Function ${un}Same
  StrCpy $R2 1
  ${If} ${FileExists} "$R0"
  ${AndIf} ${FileExists} "$R1"
    nsExec::Exec '"$SYSDIR\fc.exe" /b "$R0" "$R1"'
    Pop $R2
  ${EndIf}
FunctionEnd
!macroend
!insertmacro SAME ""
!insertmacro SAME "un."

; $R2 = 1 if Morrowind runs from the folder (its program cannot be opened for writing then).
!macro RUNNING un
Function ${un}Running
  StrCpy $R2 0
  ${If} ${FileExists} "$INSTDIR\Morrowind.exe"
    ClearErrors
    FileOpen $R3 "$INSTDIR\Morrowind.exe" a
    ${If} ${Errors}
      StrCpy $R2 1
    ${Else}
      FileClose $R3
    ${EndIf}
  ${EndIf}
FunctionEnd
!macroend
!insertmacro RUNNING ""
!insertmacro RUNNING "un."

; ---- Checks -------------------------------------------------------------------------------------------------------------------
Function .onInit
  System::Call 'kernel32::GetModuleHandle(t "ntdll.dll") p .r0'
  System::Call 'kernel32::GetProcAddress(p r0, m "wine_get_version") p .r1'
  ${If} $1 <> 0
    MessageBox MB_ICONSTOP "MGE XES does not run on Linux (Wine, Proton) yet. Please use MGE XE there:$\r$\n${OTHER_URL}" /SD IDOK
    SetErrorLevel 3
    Quit
  ${EndIf}
  ${IfNot} ${RunningX64}
  ${OrIfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "MGE XES needs 64-bit Windows 10 or 11. For older systems there is MGE XE:$\r$\n${OTHER_URL}" /SD IDOK
    SetErrorLevel 3
    Quit
  ${EndIf}
  !ifndef TESTUSER
    ; The launcher writes this key (NSIS is 32-bit, so HKLM is the view Morrowind uses).
    ReadRegStr $0 HKLM "Software\Bethesda Softworks\Morrowind" "Installed Path"
    ${If} $0 != ""
    ${AndIf} ${FileExists} "$0\Morrowind.exe"
      StrCpy $INSTDIR $0
    ${EndIf}
  !endif
FunctionEnd

Function LookAround
  StrCpy $Other ""
  !macro LOOK file
    ${If} ${FileExists} "$INSTDIR\${file}"
      StrCpy $R0 "$INSTDIR\${file}"
      StrCpy $R1 "$INSTDIR\mgexes\own\${file}"
      Call Same
      ${If} $R2 != 0
        StrCpy $Other "another program"
      ${EndIf}
    ${EndIf}
  !macroend
  !insertmacro LOOK "d3d8.dll"
  !insertmacro LOOK "dinput8.dll"
  ${If} $Other != ""
    ${If} ${FileExists} "$INSTDIR\numidium.exe"
      StrCpy $Other "Numidium"
    ${ElseIf} ${FileExists} "$INSTDIR\mgeXE.toml"
      StrCpy $Other "the G7 version of MGE XE"
    ${ElseIf} ${FileExists} "$INSTDIR\MGEXEgui.exe"
      StrCpy $Other "MGE XE"
    ${EndIf}
  ${EndIf}
FunctionEnd

Function CheckFolder
  ${IfNot} ${FileExists} "$INSTDIR\Morrowind.exe"
    MessageBox MB_ICONEXCLAMATION "There is no Morrowind.exe in$\r$\n$INSTDIR$\r$\n$\r$\nPlease select the folder Morrowind is installed in." /SD IDOK
    Abort
  ${EndIf}
  Call Running
  ${If} $R2 = 1
    MessageBox MB_ICONEXCLAMATION "Morrowind is running, or its folder cannot be written to. Please close the game and try again." /SD IDOK
    Abort
  ${EndIf}
  Call LookAround
  ${If} $Other != ""
    MessageBox MB_YESNO|MB_ICONQUESTION "This folder already uses $Other.$\r$\n$\r$\nMorrowind can only use one graphics extender at a time. Two files are shared: d3d8.dll and dinput8.dll. They will be moved to$\r$\nmgexes\replaced$\r$\nand put back when you uninstall MGE XES. Nothing else of $Other is touched.$\r$\n$\r$\nGo on?" /SD IDYES IDYES +2
    Abort
  ${EndIf}
FunctionEnd

; Puts our $Hook (d3d8.dll or dinput8.dll) into the game folder; what another program had there goes to mgexes\replaced.
Function PlaceHook
  ${If} ${FileExists} "$INSTDIR\$Hook"
    StrCpy $R0 "$INSTDIR\$Hook"
    StrCpy $R1 "$INSTDIR\mgexes\own\$Hook"
    Call Same
    ${If} $R2 != 0
      CreateDirectory "$INSTDIR\mgexes\replaced"
      ${If} ${FileExists} "$INSTDIR\mgexes\replaced\$Hook"   ; from an earlier time: kept as well
        Delete "$INSTDIR\mgexes\replaced\$Hook.older"
        Rename "$INSTDIR\mgexes\replaced\$Hook" "$INSTDIR\mgexes\replaced\$Hook.older"
      ${EndIf}
      ClearErrors
      Rename "$INSTDIR\$Hook" "$INSTDIR\mgexes\replaced\$Hook"
      ${If} ${Errors}
        MessageBox MB_ICONSTOP "$Hook could not be moved aside, so nothing was put in its place. Is the game or another program using it?" /SD IDOK
        SetErrorLevel 4
        Abort "$Hook is in use."
      ${EndIf}
      DetailPrint "Moved $Hook to mgexes\replaced"
    ${EndIf}
  ${EndIf}
  ClearErrors
  CopyFiles /SILENT "$PLUGINSDIR\hooks\$Hook" "$INSTDIR\$Hook"
  CreateDirectory "$INSTDIR\mgexes\own"
  CopyFiles /SILENT "$PLUGINSDIR\hooks\$Hook" "$INSTDIR\mgexes\own\$Hook"
  ${If} ${Errors}
    SetErrorLevel 4
    Abort "$Hook could not be written."
  ${EndIf}
FunctionEnd

; ---- Install ------------------------------------------------------------------------------------------------------------------
Section "MGE XES" SecCore
  SectionIn RO
  ${If} ${Silent}
    ${IfNot} ${FileExists} "$INSTDIR\Morrowind.exe"
      SetErrorLevel 2
      Abort "no Morrowind.exe"
    ${EndIf}
    Call Running
    ${If} $R2 = 1
      SetErrorLevel 2
      Abort "the game runs"
    ${EndIf}
  ${EndIf}

  SetOverwrite on                     ; all in our own folder
  SetOutPath "$INSTDIR\mgexes"
  File /r "${PKGDIR}\mgexes\*.*"

  DetailPrint "Asking the graphics card..."
  SetOutPath "$INSTDIR"
  nsExec::ExecToLog '"$INSTDIR\mgexes\mgexesHost64.exe" --forge-probe'
  Pop $0
  ${If} $0 != 0
    MessageBox MB_YESNO|MB_ICONEXCLAMATION|MB_DEFBUTTON2 "Your graphics card or its driver did not pass the test (DirectX 12). A newer driver may help. If the card is older than those in the list, please use MGE XE instead:$\r$\n${OTHER_URL}$\r$\n$\r$\nInstall MGE XES anyway?" /SD IDNO IDYES anyway
    ${IfNot} ${FileExists} "$INSTDIR\mgexes\own\d3d8.dll"   ; a first install: leave nothing behind
      SetOutPath "$TEMP"
      RMDir /r "$INSTDIR\mgexes"
    ${EndIf}
    SetErrorLevel 5
    Abort "The graphics card cannot run MGE XES. Nothing was changed."
    anyway:
  ${EndIf}

  SetOutPath "$PLUGINSDIR\hooks"
  File "${PKGDIR}\d3d8.dll"
  File "${PKGDIR}\dinput8.dll"
  StrCpy $Hook "d3d8.dll"
  Call PlaceHook
  StrCpy $Hook "dinput8.dll"
  Call PlaceHook

  SetOutPath "$INSTDIR"
  File "${PKGDIR}\MGEXESgui.exe"
  File "${PKGDIR}\MGE XES Readme.txt"

  ; The settings file, if there is none yet, with the player's own choices from an MGE XE in this folder.
  ExecWait '"$INSTDIR\MGEXESgui.exe" --first-run'

  ; MWSE reads the version from a file called MGEXEgui.exe. One that is there stays; if there is none, ours is put there.
  ${If} ${FileExists} "$INSTDIR\MGEXEgui.exe"
    StrCpy $R0 "$INSTDIR\MGEXEgui.exe"
    StrCpy $R1 "$INSTDIR\mgexes\own\MGEXEgui.exe"
    Call Same
    ${If} $R2 = 0
      CopyFiles /SILENT "$INSTDIR\mgexes\compat\MGEXEgui.exe" "$INSTDIR\MGEXEgui.exe"
      CopyFiles /SILENT "$INSTDIR\mgexes\compat\MGEXEgui.exe" "$INSTDIR\mgexes\own\MGEXEgui.exe"
    ${Else}
      GetDLLVersion "$INSTDIR\MGEXEgui.exe" $0 $1
      IntOp $2 $0 & 0xFFFF          ; the middle number of 0.20.4
      IntOp $3 $0 >> 16
      ${If} $3 = 0
      ${AndIf} $2 < 20
        MessageBox MB_ICONINFORMATION "MWSE will take the version of MGE from the MGEXEgui.exe that is in the folder, which is an old one. It was left as it is. Some mods may ask for a newer MGE XE." /SD IDOK
      ${EndIf}
    ${EndIf}
  ${Else}
    CopyFiles /SILENT "$INSTDIR\mgexes\compat\MGEXEgui.exe" "$INSTDIR\MGEXEgui.exe"
    CopyFiles /SILENT "$INSTDIR\mgexes\compat\MGEXEgui.exe" "$INSTDIR\mgexes\own\MGEXEgui.exe"
  ${EndIf}

  WriteUninstaller "$INSTDIR\mgexes\uninstall.exe"
  !ifndef TESTUSER
    WriteRegStr HKLM "${UNINST_KEY}" "DisplayName" "MGE XES ${VERSION}"
    WriteRegStr HKLM "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKLM "${UNINST_KEY}" "Publisher" "MGE XES"
    WriteRegStr HKLM "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKLM "${UNINST_KEY}" "UninstallString" '"$INSTDIR\mgexes\uninstall.exe"'
    WriteRegDWORD HKLM "${UNINST_KEY}" "NoModify" 1
    WriteRegDWORD HKLM "${UNINST_KEY}" "NoRepair" 1
  !endif
SectionEnd

; Our MWSE mods, one tick box each. All of them lie in Data Files\MWSE\mods\mgexes; one that is not ticked is taken out again.
!macro MOD_FILES name
  SetOutPath "$INSTDIR\Data Files\MWSE\mods\mgexes\${name}"
  File /r "${PKGDIR}\Data Files\MWSE\mods\mgexes\${name}\*.*"
!macroend
!macro META title
  SetOutPath "$INSTDIR\Data Files"
  File "${PKGDIR}\Data Files\MGE XES ${title}-metadata.toml"
!macroend

SectionGroup /e "Mods (they need MWSE)" GrpMods
  Section "Settings inside the game" SecOptions
    !insertmacro MOD_FILES "options"
  SectionEnd
  Section "Loading screens and main menu" SecScreens
    !insertmacro MOD_FILES "loadingScreens"
    SetOutPath "$INSTDIR\Data Files\Textures\mgexes\loadingScreens"
    File /r "${PKGDIR}\Data Files\Textures\mgexes\loadingScreens\*.*"
    SetOutPath "$INSTDIR\Data Files\Fonts\mgexes\loadingScreens"
    File /r "${PKGDIR}\Data Files\Fonts\mgexes\loadingScreens\*.*"
    !insertmacro META "Loading Screens"
  SectionEnd
  Section "Light of lamps, Night Eye" SecLight
    !insertmacro MOD_FILES "lightReach"
    !insertmacro MOD_FILES "nightEye"
  SectionEnd
  Section "Your body in first person" SecBody
    !insertmacro MOD_FILES "bodyPose"
  SectionEnd
  Section "Free camera" SecCamera
    !insertmacro MOD_FILES "freeCamera"
    !insertmacro META "Free Camera"
  SectionEnd
  Section "Doors without the fade" SecFader
    !insertmacro MOD_FILES "cellFaderFix"
  SectionEnd
  Section "Doors on the small map" SecDoors
    !insertmacro MOD_FILES "minimapDoors"
  SectionEnd
  Section "Tamriel Data repairs" SecTamriel
    !insertmacro MOD_FILES "tamrielDataFixes"
    !insertmacro META "Tamriel Data Fixes"
  SectionEnd
SectionGroupEnd

Section "-Mods not wanted"
  !macro TAKE_OUT section name
    ${IfNot} ${SectionIsSelected} ${section}
      RMDir /r "$INSTDIR\Data Files\MWSE\mods\mgexes\${name}"
  !macroend
  !insertmacro TAKE_OUT ${SecOptions} "options"
  ${EndIf}
  !insertmacro TAKE_OUT ${SecScreens} "loadingScreens"
    RMDir /r "$INSTDIR\Data Files\Textures\mgexes\loadingScreens"
    RMDir /r "$INSTDIR\Data Files\Fonts\mgexes\loadingScreens"
    Delete "$INSTDIR\Data Files\MGE XES Loading Screens-metadata.toml"
  ${EndIf}
  !insertmacro TAKE_OUT ${SecLight} "lightReach"
    RMDir /r "$INSTDIR\Data Files\MWSE\mods\mgexes\nightEye"
  ${EndIf}
  !insertmacro TAKE_OUT ${SecBody} "bodyPose"
  ${EndIf}
  !insertmacro TAKE_OUT ${SecCamera} "freeCamera"
    Delete "$INSTDIR\Data Files\MGE XES Free Camera-metadata.toml"
  ${EndIf}
  !insertmacro TAKE_OUT ${SecFader} "cellFaderFix"
  ${EndIf}
  !insertmacro TAKE_OUT ${SecDoors} "minimapDoors"
  ${EndIf}
  !insertmacro TAKE_OUT ${SecTamriel} "tamrielDataFixes"
    Delete "$INSTDIR\Data Files\MGE XES Tamriel Data Fixes-metadata.toml"
  ${EndIf}
SectionEnd

!ifndef TESTUSER
Section "Visual C++ and DirectX files" SecRuntimes
  SetOutPath "$PLUGINSDIR\redist"
  File "${REDISTDIR}\VC_redist.x86.exe"
  File "${REDISTDIR}\VC_redist.x64.exe"
  File "${REDISTDIR}\vc_redist_2010.x86.exe"
  File /r "${REDISTDIR}\dx"
  DetailPrint "Visual C++ 2015-2022 (x86)..."
  ExecWait '"$PLUGINSDIR\redist\VC_redist.x86.exe" /install /quiet /norestart'
  DetailPrint "Visual C++ 2015-2022 (x64)..."
  ExecWait '"$PLUGINSDIR\redist\VC_redist.x64.exe" /install /quiet /norestart'
  DetailPrint "Visual C++ 2010 (x86)..."
  ExecWait '"$PLUGINSDIR\redist\vc_redist_2010.x86.exe" /q /norestart'
  DetailPrint "DirectX 9 files (June 2010)..."
  ExecWait '"$PLUGINSDIR\redist\dx\DXSETUP.exe" /silent'
  SetOutPath "$INSTDIR"
SectionEnd
!endif

; MWSE's own updater must lie in the game folder (it installs to where it is). One that is there is used.
Section /o "Download or update MWSE (internet)" SecMWSE
  !ifndef TESTUSER
  SetOutPath "$INSTDIR"
  ${IfNot} ${FileExists} "$INSTDIR\MWSE-Update.exe"
    CopyFiles /SILENT "$INSTDIR\mgexes\compat\MWSE-Update.exe" "$INSTDIR\MWSE-Update.exe"
  ${EndIf}
  ${IfNot} ${FileExists} "$INSTDIR\Newtonsoft.Json.dll"
    CopyFiles /SILENT "$INSTDIR\mgexes\compat\Newtonsoft.Json.dll" "$INSTDIR\Newtonsoft.Json.dll"
  ${EndIf}
  DetailPrint "MWSE's updater opens a window; press a key there when it is done..."
  ExecWait '"$INSTDIR\MWSE-Update.exe"'
  !endif
SectionEnd

; MWSE: offered if it is missing, left alone if it is there.
Function WantMWSE
  ${If} ${FileExists} "$INSTDIR\MWSE.dll"
    !insertmacro UnselectSection ${SecMWSE}
  ${Else}
    !insertmacro SelectSection ${SecMWSE}
  ${EndIf}
FunctionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore}    "The renderer and its settings program. Required."
  !insertmacro MUI_DESCRIPTION_TEXT ${GrpMods}    "Small mods made for MGE XES, in a folder of their own."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecOptions} "Change the graphics while you look at them: Options, Mod Config, MGE XES."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecScreens} "Drawn creatures and hints while the game loads, and views of the land behind the main menu."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecLight}   "Lamps and candles light more of a room, as the renderer needs, and the Night Eye spell works. Without it, rooms are dark."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecBody}    "Your shadow and your reflection move as your arms do in first person."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCamera}  "Leave your body and fly the camera anywhere."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecFader}   "Morrowind fades out for a second at every door after some loads. This stops it."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDoors}   "Doors show on the small map as soon as they are in its range."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecTamriel} "Repairs a crash after a new game, and stops in snow. Done in memory: no file of Tamriel Data is changed. Does nothing without Tamriel Data."
  !ifndef TESTUSER
  !insertmacro MUI_DESCRIPTION_TEXT ${SecRuntimes} "Microsoft's files that MGE XES needs. What is there already is skipped."
  !endif
  !insertmacro MUI_DESCRIPTION_TEXT ${SecMWSE}    "Gets the newest MWSE, which Lua mods need. It needs Morrowind Code Patch. Not ticked if you have MWSE: it is yours to update."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

; ---- Uninstall ----------------------------------------------------------------------------------------------------------------
Function un.onInit
  GetFullPathName $INSTDIR "$INSTDIR\.."      ; the uninstaller lies in mgexes
FunctionEnd

Function un.TakeHook
  StrCpy $R0 "$INSTDIR\$Hook"
  StrCpy $R1 "$INSTDIR\mgexes\own\$Hook"
  Call un.Same
  ${If} $R2 = 0
    Delete "$INSTDIR\$Hook"
  ${EndIf}
  ${If} ${FileExists} "$INSTDIR\mgexes\replaced\$Hook"
  ${AndIfNot} ${FileExists} "$INSTDIR\$Hook"  ; there is one only if another program came after us
    Rename "$INSTDIR\mgexes\replaced\$Hook" "$INSTDIR\$Hook"
    DetailPrint "Put back $Hook"
  ${EndIf}
FunctionEnd

Section "Uninstall"
  ${IfNot} ${FileExists} "$INSTDIR\mgexes\own\d3d8.dll"
    SetErrorLevel 2
    Abort "This is not an MGE XES folder."
  ${EndIf}
  Call un.Running
  ${If} $R2 = 1
    MessageBox MB_ICONEXCLAMATION "Morrowind is running. Please close it and try again." /SD IDOK
    SetErrorLevel 2
    Abort "Morrowind is running."
  ${EndIf}
  SetOutPath "$TEMP"
  StrCpy $Hook "d3d8.dll"
  Call un.TakeHook
  StrCpy $Hook "dinput8.dll"
  Call un.TakeHook
  StrCpy $Hook "MGEXEgui.exe"
  Call un.TakeHook
  Delete "$INSTDIR\MGEXESgui.exe"
  Delete "$INSTDIR\MGE XES Readme.txt"
  !include "${UNINST_LIST}"
  RMDir /r "$INSTDIR\mgexes\own"
  Delete "$INSTDIR\mgexes\uninstall.exe"

  ; What was made while playing: kept unless the player says so. (Only if nothing of another program is still in mgexes\replaced.)
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Also delete what MGE XES made here: its settings, logs, distant land and converted textures?" /SD IDNO IDNO keep
    RMDir /r "$INSTDIR\Data Files\distantland_xes"
    RMDir /r "$INSTDIR\Data Files\Textures\mgexes\pbr"
    RMDir "$INSTDIR\Data Files\Textures\mgexes"
    ${If} ${FileExists} "$INSTDIR\mgexes\replaced\*.dll"
    ${OrIf} ${FileExists} "$INSTDIR\mgexes\replaced\*.older"
      DetailPrint "mgexes\replaced is kept: it holds files of another program"
    ${Else}
      RMDir /r "$INSTDIR\mgexes"
    ${EndIf}
  keep:
  RMDir "$INSTDIR\mgexes\replaced"
  RMDir "$INSTDIR\mgexes"
  !ifndef TESTUSER
    DeleteRegKey HKLM "${UNINST_KEY}"
  !endif
SectionEnd
