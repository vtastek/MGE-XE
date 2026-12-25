@echo off
set "D=%LOCALAPPDATA%\essthumb"
regsvr32 /s /u "%D%\essthumb.dll" && echo Unregistered.
del "%D%\essthumb.dll" 2>nul
rmdir "%D%" 2>nul
