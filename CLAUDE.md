# Project notes

## Where to run things
- Anything that uses significant resources, needs a GPU, or would work better on a GPU/TPU runs on
  **Kaggle**, not locally or in an agent sandbox. That includes model training and large evaluations.
- Locally / in the sandbox: only editing, unit tests and tiny smoke checks.
- Kaggle runs are started with `tools/kaggle_push.ps1` (Windows) or `tools/kaggle_push.sh`.
- Kaggle username: `tswaft123`. Use it in commands instead of a placeholder.
