@echo off
chcp 65001 >nul
cd /d %~dp0
set PYTHONPATH=%cd%
set FACE_DB_DIALECT=sqlite
set PY=
where python >nul 2>&1 && set PY=python
if "%PY%"=="" if exist "%~dp0..\face_recognition\face\Scripts\python.exe" set "PY=%~dp0..\face_recognition\face\Scripts\python.exe"
if "%PY%"=="" (
  echo 未找到 Python
  pause
  exit /b 1
)
echo http://127.0.0.1:8002
"%PY%" -m uvicorn backend.app:app --host 127.0.0.1 --port 8002
pause
