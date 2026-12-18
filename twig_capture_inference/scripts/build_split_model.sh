#!/bin/bash
# Build the in-browser split model from a splitter checkpoint and check it.
# Nothing is served: the folder it writes is for whoever decides where.
#
#   cd <neuroglancer-tc>/twig_capture_inference      # on O2
#   sbatch scripts/build_split_model.sh <run> <epoch>       e.g. splitter2_hard 10
#
# Writes $SPLITTER/models_onnx/<run>_ep<epoch>/ with the video network (as
# build_browser_model.sh makes the merge model's), stage_a.json and
# fusion.json (export_split_model.py). Never overwrites: browsers cache by
# URL, so a new model needs a new folder. See SPLITTER_BROWSER.md.
#SBATCH -p short
#SBATCH -t 0-02:00
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -J splitter_model
#SBATCH -o splitter_model_%j.out
set -euo pipefail; umask 002; unset PYTHONPATH
RUN=${1:?usage: sbatch scripts/build_split_model.sh <run> <epoch>}
EP=${2:?epoch}
HTEM=/n/data3_vast/hms/neurobio/htem2
SPLITTER=${SPLITTER:-$HTEM/twig_capture/splitter}
TWIGCAPTURE=${TWIGCAPTURE:-$HTEM/users/ab714/twigcapture-splitter}
PY=${PY:-$HTEM/users/ab714/envs/tc_crantb/bin/python}             # scikit-learn, PyTorch
PY_ONNX=${PY_ONNX:-$HTEM/users/ab714/envs/tc_onnx/bin/python}
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}/scripts
DIR=$SPLITTER/models/$RUN
CKPT=$DIR/local_classifier_ckpt_$(printf %04d "$EP").pth
OUT=${OUT:-$SPLITTER/models_onnx/${RUN}_ep$EP}
[ -f "$CKPT" ] || { echo "no such checkpoint: $CKPT"; exit 1; }
[ -e "$OUT/split_fp32c2d.onnx" ] && { echo "$OUT exists"; exit 1; }
WORK=$(mktemp -d "${TMPDIR:-/tmp}/split_model_XXXX")
trap 'rm -rf "$WORK"' EXIT

"$PY" "$HERE/export_split_model.py" "$SPLITTER" "$DIR" "$EP" "$OUT" --splitter "$TWIGCAPTURE/scripts/splitter"
"$PY_ONNX" "$TWIGCAPTURE/scripts/export_local_onnx.py" "$CKPT" "$WORK/export_fp32.onnx"
PYTHONWARNINGS=ignore "$PY_ONNX" "$HERE/make_bench_assets.py" "$WORK/export_fp32.onnx" "$CKPT" "$WORK" >/dev/null
"$PY_ONNX" "$HERE/conv3d_as_conv2d.py" "$WORK/export_fp32.onnx" "$WORK/local_fp32c2d.onnx" concat
CHECK=$("$PY_ONNX" "$HERE/check_onnx.py" "$WORK" "$WORK/local_fp32c2d.onnx")
echo "$CHECK"
DP=$(sed -nE 's/.*max\|dp\|=([0-9.e+-]+).*/\1/p' <<<"$CHECK")
"$PY" -c "import sys; sys.exit(0 if float('$DP') <= 1e-4 else 1)" || {
  echo "FAILED: rewritten model differs from PyTorch (max|dp| $DP)"; exit 1; }
cp "$WORK/local_fp32c2d.onnx" "$OUT/split_fp32c2d.onnx"
{
  echo "name        ${RUN}_ep$EP"
  echo "checkpoint  $CKPT"
  echo "built       $(date -u +%Y-%m-%dT%H:%M:%SZ) by $USER"
  echo "check       $CHECK"
  (cd "$OUT" && sha256sum split_fp32c2d.onnx stage_a.json fusion.json)
} >"$OUT/MODEL.txt"
cat "$OUT/MODEL.txt"
