#!/usr/bin/env bash
# Rebuild and execute every notebook from a clean kernel, in order.
# Usage: bash run_all.sh            (all notebooks)
#        bash run_all.sh 02 03      (only the notebooks whose name starts with these numbers)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
KERNEL="${KERNEL:-python3}"
sel=("$@")
for py in notebooks/py/*.py; do
  name=$(basename "$py" .py)
  if [ ${#sel[@]} -gt 0 ]; then
    keep=0; for s in "${sel[@]}"; do [[ "$name" == "$s"* ]] && keep=1; done
    [ $keep -eq 1 ] || continue
  fi
  echo "=== $name"
  jupytext --to ipynb --output "notebooks/$name.ipynb" "$py" >/dev/null
  start=$(date +%s)
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 \
      --ExecutePreprocessor.kernel_name="$KERNEL" "notebooks/$name.ipynb"
  echo "$name finished in $(( $(date +%s) - start )) s"
done
