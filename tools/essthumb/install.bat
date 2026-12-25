@echo off
rem For this user only, no administrator rights. The dll goes to %LOCALAPPDATA%\essthumb.
set "D=%LOCALAPPDATA%\essthumb"
if not exist "%D%" mkdir "%D%"
copy /y "%~dp0build\essthumb.dll" "%D%\" >nul || (echo Could not copy: close Explorer windows showing saves and retry & exit /b 1)
regsvr32 /s "%D%\essthumb.dll" && echo Installed. || echo Registration failed.
