#!/bin/bash
# ============================================================
# CARER Full Pipeline
#
# Usage:
#   bash run_all.sh                  # run everything
#   bash run_all.sh preprocess       # just step 01
#   bash run_all.sh retrieval        # just step 02
#   bash run_all.sh rationales       # just step 03  (needs OPENAI_API_KEY)
#   bash run_all.sh train            # just step 04
#   bash run_all.sh train hf         # train heart-failure task
# ============================================================
set -e
CFG="config.yaml"
STEP="${1:-all}"
TASK="${2:-diagnosis}"

run_preprocess() {
    echo ""; echo "===== Step 01: Preprocess MIMIC-III ====="
    python step01_preprocess.py --config $CFG
}

run_retrieval() {
    echo ""; echo "===== Step 02: PrimeKG Retrieval ====="
    python step02_retrieval.py --config $CFG
}

run_rationales() {
    echo ""; echo "===== Step 03: Generate Rationales (GPT-3.5) ====="
    if [ -z "$OPENAI_API_KEY" ]; then
        echo "ERROR: export OPENAI_API_KEY=sk-..."
        exit 1
    fi
    python step03_rationales.py --config $CFG --resume
}

run_train() {
    echo ""; echo "===== Step 04: Train ($TASK) ====="
    python train.py --config $CFG --task $TASK
}

case "$STEP" in
    preprocess) run_preprocess ;;
    retrieval)  run_retrieval  ;;
    rationales) run_rationales ;;
    train)      run_train      ;;
    all)
        run_preprocess
        run_retrieval
        run_rationales
        run_train
        ;;
    *)  echo "Unknown step: $STEP"; exit 1 ;;
esac

echo ""; echo "Done."
