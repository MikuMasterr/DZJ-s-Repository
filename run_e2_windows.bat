@echo off
REM E2 only: P2 + BiFPN + Shape-IoU. Does not retrain E0 or E1.
cd /d "%~dp0"
set PYTHON=D:\anaconda3\envs\yolov11\python.exe

"%PYTHON%" check_loss_patch.py
if errorlevel 1 exit /b 1

"%PYTHON%" train_fire_loss_iterations.py --stage loss --loss-experiments E2
pause
