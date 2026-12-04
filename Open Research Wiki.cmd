@echo off
cd /d "%~dp0"
node wiki\server.mjs --open
if errorlevel 1 pause
