#!/usr/bin/env bash

set -euo pipefail

cd /root/sj-tmp/work/g1-rl-wholebody

PY=/root/sj-tmp/work/conda/envs/isaaclab/bin/python

export PYTHONPATH="$PWD/training:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

BASE="$PWD/artifacts/phase2a/gate0"

OUT=$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")

printf '%s\n' "$OUT" > "$BASE/latest_run.txt"

rm -f "$BASE/exit_code.txt"

trap 'RC=$?; echo "$RC" > "$OUT/exit_code.txt"; echo "$RC" > "$BASE/exit_code.txt"; echo "GATE0 EXIT CODE: $RC"' EXIT

echo "RUN_DIR: $OUT"

echo "=== GPU ==="

nvidia-smi

DRIVER=$(nvidia-smi \
    --query-gpu=driver_version \
    --format=csv,noheader | head -n 1)

for LIB in EGL_nvidia GLX_nvidia nvidia-glcore nvidia-eglcore nvidia-glsi
do
    FILE="/usr/lib/x86_64-linux-gnu/lib${LIB}.so.${DRIVER}"

    if [ ! -s "$FILE" ]; then
        echo "Invalid graphics library: $FILE"
        exit 2
    fi

    echo "PASS: $FILE"
done

mkdir -p "$BASE/vulkan"

ICD="$BASE/vulkan/EGL_${DRIVER}_icd.json"

cat > "$ICD" <<EOF
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.${DRIVER}",
        "api_version": "1.3"
    }
}
EOF

unset VK_DRIVER_FILES

export VK_ICD_FILENAMES="$ICD"

export XDG_RUNTIME_DIR

XDG_RUNTIME_DIR=$(mktemp -d /tmp/g1-recovery-runtime.XXXXXX)

chmod 700 "$XDG_RUNTIME_DIR"

echo "=== EGL VULKAN PREFLIGHT ==="

timeout 30s vulkaninfo --summary \
    > "$OUT/vulkan.log" 2>&1

grep -E 'vendorID|deviceType|deviceName|driverInfo' \
    "$OUT/vulkan.log"

grep -Eq 'vendorID[[:space:]]*=[[:space:]]*0x10de' \
    "$OUT/vulkan.log"

grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' \
    "$OUT/vulkan.log"

echo "Vulkan preflight: PASS"

echo "=== CUDA PREFLIGHT ==="

"$PY" - <<'PY'
import torch

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))

x = torch.randn(1024, 1024, device="cuda:0")
y = x @ x

torch.cuda.synchronize()

assert torch.isfinite(y).all()

print("CUDA preflight: PASS")
PY

echo "=== PHYSX COLLISION VALIDATION ==="

for CASE in nominal left right
do
    echo "=== PHYSX COLLISION CHECK: $CASE ==="

    timeout --kill-after=10s 600s \
        "$PY" -u training/scripts/verify_recovery_isaac.py \
        --case "$CASE" \
        --headless \
        --device cuda:0 \
        --json-out "$OUT/physx_${CASE}.json" \
        > "$OUT/physx_${CASE}.log" 2>&1

    tail -n 10 "$OUT/physx_${CASE}.log"

    "$PY" - "$OUT/physx_${CASE}.json" "$CASE" <<'PY'
import json
import sys

from g1_wholebody.fall_recovery.asset_contract import (
    ASSET_HASHES,
)

with open(sys.argv[1]) as f:
    report = json.load(f)

case = sys.argv[2]

assert report["status"] == "PASS", report
assert report["case"] == case
assert report["asset_hashes"] == ASSET_HASHES

if case == "nominal":
    assert report["peak_body_net_contact_force_n"] <= 0.1
else:
    assert report["contact"]["vertical_force_n"] > 1.0
    assert report["active_robot_colliders"] == [
        report["palm_collision_path"]
    ]

print(f"{case}: PASS")
PY

done

echo "=== RECOVERY PPO SMOKE TEST ==="

timeout --kill-after=15s 1200s \
    "$PY" -u training/scripts/train_fall_recovery.py \
    --gate0 \
    --headless \
    --device cuda:0 \
    --num_envs 64 \
    --max_iterations 20 \
    --save_interval 10 \
    --run_name recovery_gate0 \
    --postures all \
    --critic-mode multi \
    --seed 42 \
    --initial-pull-force 200 \
    --lambda-l2c2-actor 0.1 \
    --lambda-l2c2-critic 0.1 \
    > "$OUT/train.log" 2>&1

echo "=== GATE 0 EXECUTION COMPLETE ==="
