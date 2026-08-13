@echo off
REM Run only after E0~E3 are complete. Reads stage_summary.json and selects the
REM loss with the best validation mAP50-95, then trains it at 800 and 960.
cd /d "%~dp0"
set PYTHON=D:\anaconda3\envs\yolov11\python.exe

"%PYTHON%" train_fire_loss_iterations.py --stage resolution --best-loss auto
pause
