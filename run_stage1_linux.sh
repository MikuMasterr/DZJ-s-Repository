#!/usr/bin/env bash
set -e
REF_ARGS="runs/YOUR_OLD_P2_BIFPN_RUN/args.yaml"
MODEL="models/YOUR_EXACT_P2_BIFPN.yaml"

python check_loss_patch.py
python train_fire_loss_iterations.py \
  --reference-args "$REF_ARGS" \
  --model "$MODEL" \
  --weights yolo11n.pt \
  --stage loss
