@echo off
rem Builds essthumb.dll (64-bit, no runtime to install) and test.exe into build\
cd /d "%~dp0"
if not exist build mkdir build
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath`) do set VS=%%i
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /W4 /WX /O1 /MT /LD /DUNICODE /D_UNICODE essthumb.cpp /Fobuild\ /Febuild\essthumb.dll /link /DEF:essthumb.def shlwapi.lib shell32.lib gdi32.lib user32.lib advapi32.lib ole32.lib || exit /b 1
cl /nologo /W3 /O1 /MT /DUNICODE /D_UNICODE /D_CRT_SECURE_NO_WARNINGS test.cpp /Fobuild\ /Febuild\test.exe /link shlwapi.lib gdi32.lib ole32.lib user32.lib || exit /b 1
