#!/usr/bin/env bash
# Push the training notebook to Kaggle and start it on a GPU. Run on your own machine.
#   export KAGGLE_USERNAME=<you> KAGGLE_API_TOKEN=<token from kaggle.com/settings/api>
#   tools/kaggle_push.sh
#   kaggle kernels status $KAGGLE_USERNAME/2048-ai-train
#   kaggle kernels output $KAGGLE_USERNAME/2048-ai-train -p out/   # log + model.json
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp notebooks/kaggle_train.ipynb "$dir/train.ipynb"
sed "s/KAGGLE_USERNAME/${KAGGLE_USERNAME:?set KAGGLE_USERNAME}/" kaggle/kernel-metadata.json > "$dir/kernel-metadata.json"
kaggle kernels push -p "$dir" --accelerator NvidiaTeslaT4
