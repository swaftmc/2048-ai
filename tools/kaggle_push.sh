#!/usr/bin/env bash
# Push the training notebook to Kaggle and start it on a GPU. Run on your own machine.
#   kaggle auth login    # once, opens the browser (or set KAGGLE_API_TOKEN instead)
#   tools/kaggle_push.sh
#   kaggle kernels status <you>/2048-ai-train
#   kaggle kernels output <you>/2048-ai-train -p out/   # log + model.json
set -euo pipefail
cd "$(dirname "$0")/.."
user=${KAGGLE_USERNAME:-$(kaggle config view | sed -n 's/^- username: //p' | head -1)}
if [ -z "$user" ] || [ "$user" = None ]; then
    echo "Not logged in. Run 'kaggle auth login' or set KAGGLE_USERNAME." >&2
    exit 1
fi
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp notebooks/kaggle_train.ipynb "$dir/train.ipynb"
sed "s/KAGGLE_USERNAME/$user/" kaggle/kernel-metadata.json > "$dir/kernel-metadata.json"
kaggle kernels push -p "$dir" --accelerator NvidiaTeslaT4
echo "Status:  kaggle kernels status $user/2048-ai-train"
echo "Results: kaggle kernels output $user/2048-ai-train -p out"
