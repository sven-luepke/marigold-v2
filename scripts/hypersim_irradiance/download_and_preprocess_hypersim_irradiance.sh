#!/usr/bin/env bash
# Usage: bash scripts/hypersim_irradiance/download_and_preprocess_hypersim_irradiance.sh
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DATASETS="${DEPTH_ASSETS_DIR:-${ROOT}/assets}/datasets"
WORK="${WORK_DIR:-${DATASETS}/hypersim_irradiance_work}"
OUTPUT="${HYPERSIM_IRRADIANCE_DATASET_DIR:-${DATASETS}/marigold_train_irradiance}"
COMMIT=c85b2879c8da8ded2f4c24d2630c1ab4451999b2
mkdir -p "${WORK}"
if [[ ! -s "${WORK}/download.py" ]]; then
    curl --fail --location --retry 8 --retry-all-errors --connect-timeout 30 \
        --output "${WORK}/download.py.part" \
        "https://raw.githubusercontent.com/apple/ml-hypersim/${COMMIT}/contrib/99991/download.py"
    mv -- "${WORK}/download.py.part" "${WORK}/download.py"
fi

exec python -u "${ROOT}/scripts/hypersim_irradiance/run_hypersim_irradiance_pipeline.py" \
    --selective-downloader "${WORK}/download.py" \
    --filtered-list-dir "${ROOT}/evaluation/data_split/hypersim_iid" \
    --work-dir "${WORK}" --output-dir "${OUTPUT}" --workers "${WORKERS:-16}"
