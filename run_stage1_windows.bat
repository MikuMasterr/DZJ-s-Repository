@echo off
REM E0~E3: CIoU/WIoU/Shape-IoU/Inner-CIoU at 640. Paths are preconfigured.
cd /d "%~dp0"
set PYTHON=D:\anaconda3\envs\yolov11\python.exe

"%PYTHON%" check_loss_patch.py
if errorlevel 1 exit /b 1

"%PYTHON%" train_fire_loss_iterations.py --stage loss
pause
