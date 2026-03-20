@echo off
chcp 65001 >nul
:loop
python webui.py
echo Exit code: %errorlevel%
if %errorlevel% equ 42 goto loop
