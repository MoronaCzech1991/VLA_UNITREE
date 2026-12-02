#!/usr/bin/env bash
# Run from the repository root with the simulation environment activated.
set -euo pipefail

assets=${1:-"$HOME/mujoco-demo/mujoco_menagerie/unitree_g1"}
run_dir=${2:-"runs/g1-color-training"}
mkdir -p "$run_dir"
python -u -m training.collect_motors --assets "$assets" --output "$run_dir/demos" --device cuda:0 --show
python -u -m training.embed_motors "$run_dir/demos" --device cuda:0
python -u -m training.fit_g1_adapter "$run_dir/demos" --output "$run_dir/motor.npz" --device cuda:0
python -u -m training.fit_box_colors --assets "$assets" --checkpoint "$run_dir/motor.npz" \
    --output "$run_dir/control.npz" --device cuda:0 --show
python -u -m training.fit_commands "$run_dir/demos" --device cuda:0 --output "$run_dir/commands.npz"
