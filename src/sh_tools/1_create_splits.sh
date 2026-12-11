#!/bin/bash
set -e

# Set the Python command for creating splits
python create_splits_seq.py \
    --metadata_csv "${ELSIP_METADATA_CSV:?Set ELSIP_METADATA_CSV to your local metadata CSV}" \
    --task Eye_9tasks \
    --seed 1 \
    --k 10

echo "Data splits creation completed!" 