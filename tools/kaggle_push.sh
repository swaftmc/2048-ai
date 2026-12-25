#!/usr/bin/env bash
# Push the training notebook to Kaggle and start it on a GPU. Run on your own machine.
#   kaggle auth login    # once, opens the browser (or set KAGGLE_API_TOKEN instead)
#   tools/kaggle_push.sh          # neural net taught by the n-tuple network (GPU, ~10 h)
#   tools/kaggle_push.sh ntuple   # n-tuple network alone (CPU, no GPU quota)
#   tools/kaggle_push.sh finetune # improve the net from a finished distill run (GPU, ~2.5 h)
#   tools/kaggle_push.sh 32k      # train the ntuple run further, aimed at 32768 (CPU, ~11 h)
#   tools/kaggle_push.sh net      # TD from scratch on a GPU
#   kaggle kernels status <you>/2048-ai-train
#   kaggle kernels output <you>/2048-ai-train -p out/   # log + model.json
set -euo pipefail
if [ "${1:-distill}" = distill ]; then
    notebook=kaggle_distill.ipynb meta=kernel-metadata-distill.json slug=2048-ai-distill gpu="--accelerator NvidiaTeslaT4"
elif [ "$1" = finetune ]; then
    notebook=kaggle_finetune.ipynb meta=kernel-metadata-finetune.json slug=2048-ai-finetune gpu="--accelerator NvidiaTeslaT4"
elif [ "$1" = 32k ]; then
    notebook=kaggle_32k.ipynb meta=kernel-metadata-32k.json slug=2048-ai-32k gpu=""
elif [ "$1" = net ]; then
    notebook=kaggle_train.ipynb meta=kernel-metadata.json slug=2048-ai-train gpu="--accelerator NvidiaTeslaT4"
else
    notebook=kaggle_ntuple.ipynb meta=kernel-metadata-ntuple.json slug=2048-ai-ntuple gpu=""
fi
cd "$(dirname "$0")/.."
user=${KAGGLE_USERNAME:-$(kaggle config view | sed -n 's/^- username: //p' | head -1)}
if [ -z "$user" ] || [ "$user" = None ]; then
    echo "Not logged in. Run 'kaggle auth login' or set KAGGLE_USERNAME." >&2
    exit 1
fi
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
# the code travels inside the notebook, so the GitHub repo can be private
python3 tools/bundle_notebook.py "notebooks/$notebook" "$dir/train.ipynb"
sed "s/KAGGLE_USERNAME/$user/g" "kaggle/$meta" > "$dir/kernel-metadata.json"
kaggle kernels push -p "$dir" $gpu
echo "Status:  kaggle kernels status $user/$slug"
echo "Results: kaggle kernels output $user/$slug -p out"
