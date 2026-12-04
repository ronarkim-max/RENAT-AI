@echo off
title RENAT PC runner
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0runner.ps1"
pause
