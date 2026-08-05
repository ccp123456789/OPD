#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/../.." && pwd)
DATA_DIR=${SKYSQL_DATA_DIR:-"${PROJECT_DIR}/data/skysql"}
DATASET_REVISION="6e8a72498735fb3849bed0eda48086bad34f592d"
DATASET_BASE_URL="https://huggingface.co/datasets/VerlTool/SkyRL-SQL-Reproduction/resolve/${DATASET_REVISION}"

mkdir -p "${DATA_DIR}"

download_and_verify() {
    local url=$1
    local output=$2
    local expected_sha256=$3

    if [[ -f "${output}" ]]; then
        local current_sha256
        current_sha256=$(shasum -a 256 "${output}" | awk '{print $1}')
        if [[ "${current_sha256}" == "${expected_sha256}" ]]; then
            echo "Verified existing file: ${output}"
            return
        fi
        echo "Existing file has a different checksum; resuming/re-downloading: ${output}" >&2
    fi

    curl -L --fail --retry 5 -C - --progress-bar -o "${output}" "${url}"

    local actual_sha256
    actual_sha256=$(shasum -a 256 "${output}" | awk '{print $1}')
    if [[ "${actual_sha256}" != "${expected_sha256}" ]]; then
        echo "Checksum mismatch for ${output}" >&2
        echo "expected: ${expected_sha256}" >&2
        echo "actual:   ${actual_sha256}" >&2
        exit 1
    fi
}

download_and_verify \
    "${DATASET_BASE_URL}/data/train-00000-of-00001.parquet?download=true" \
    "${DATA_DIR}/source_train.parquet" \
    "1abfd4c6e63b9ddd29b6062ca2beb68b6dc124914b3a2cfdb02c4ac94ab95ad2"

download_and_verify \
    "${DATASET_BASE_URL}/data/test-00000-of-00001.parquet?download=true" \
    "${DATA_DIR}/source_test.parquet" \
    "591ccdfe0e34d0b9438ea87da639c49aecdde8c8e1488245dba7effe0bbe0545"

download_and_verify \
    "${DATASET_BASE_URL}/databases.zip?download=true" \
    "${DATA_DIR}/databases.zip" \
    "5e72dcd1d0c425df3d7b193fdfe9694fdca91fc841b58610a5b2fbc5070c4d7d"

sqlite_count=0
if [[ -d "${DATA_DIR}/databases" ]]; then
    sqlite_count=$(find "${DATA_DIR}/databases" -type f -name '*.sqlite' | wc -l | tr -d ' ')
fi

if [[ "${sqlite_count}" == "17025" ]]; then
    echo "Verified existing database extraction: ${sqlite_count} SQLite files"
else
    unsafe_zip_entry=$(unzip -Z1 "${DATA_DIR}/databases.zip" | awk '
        /(^\/|(^|\/)\.\.(\/|$))/ && !found {print; found=1}
    ')
    if [[ -n "${unsafe_zip_entry}" ]]; then
        echo "Refusing to extract unsafe zip entry: ${unsafe_zip_entry}" >&2
        exit 1
    fi

    echo "Extracting databases into ${DATA_DIR}"
    unzip -q -o "${DATA_DIR}/databases.zip" -d "${DATA_DIR}"
fi

python3 "${SCRIPT_DIR}/prepare_skysql.py" \
    --source-train "${DATA_DIR}/source_train.parquet" \
    --source-test "${DATA_DIR}/source_test.parquet" \
    --databases-dir "${DATA_DIR}/databases" \
    --save-dir "${DATA_DIR}"
