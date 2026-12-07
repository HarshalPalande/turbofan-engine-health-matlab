#!/usr/bin/env bash
# Downloads NASA C-MAPSS FD001 (turbofan engine degradation simulation) into data/.
# Original source: NASA Prognostics Center of Excellence Data Set Repository
#   https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
# This script uses a public GitHub mirror of the unmodified text files.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
BASE="https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
for f in train_FD001.txt test_FD001.txt RUL_FD001.txt; do
  echo "Downloading $f"
  curl -fsSL -o "data/$f" "$BASE/$f"
done
wc -l data/*.txt
