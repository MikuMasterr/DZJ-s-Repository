@echo off
REM E3 only: P2 + BiFPN + Inner-CIoU. Does not retrain E0, E1 or E2.
cd /d "%~dp0"
set PYTHON=D:\anaconda3\envs\yolov11\python.exe

"%PYTHON%" check_loss_patch.py
if errorlevel 1 exit /b 1

"%PYTHON%" train_fire_loss_iterations.py --stage loss --loss-experiments E3
pause
