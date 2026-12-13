#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"

: "${COCO_ROOT:?Set COCO_ROOT to the COCO 2017 directory}"
python_bin=${PYTHON:-python}
devices=${GPUS:-0,1,2,3}
weights_dir=${WEIGHTS_DIR:-weights}
project=${PROJECT:-runs/coco640-flip-paired-reproduce}
export NO_ALBUMENTATIONS_UPDATE=1

mkdir -p "$project"
exec 9>"$project/queue.lock"
flock -n 9

"$python_bin" screen_direction_c.py --paired-start --coco "$COCO_ROOT" \
    --weights-dir "$weights_dir" --device "$devices" --project "$project"

for name in quality_ld_flip_teacher quality_ld_flip_teacher-supervised-seed0 \
            quality_ld_flip_teacher-seed1 quality_ld_flip_teacher-supervised-seed1; do
    "$python_bin" screen_direction_c.py --device "$devices" --extra-epochs 20 --extension-lr 1.09e-5 \
        --extend "$project/$name" --project "$project"
    "$python_bin" screen_direction_c.py --device "$devices" --extra-epochs 70 --extension-lr 1.09e-5 \
        --extend "$project/$name-e30" --project "$project"
done
