@echo off
REM Continue loss ablation: run only E1 WIoU, E2 Shape-IoU, E3 Inner-CIoU.
REM E0 CIoU has already finished and will NOT be retrained.
cd /d "%~dp0"
set PYTHON=D:\anaconda3\envs\yolov11\python.exe

"%PYTHON%" check_loss_patch.py
if errorlevel 1 exit /b 1

"%PYTHON%" train_fire_loss_iterations.py --stage loss --loss-experiments E1,E2,E3
pause
