#!/bin/bash
# Automated Ablation Study Runner for PerceptPAR
# Usage: ./scripts/run_ablations.sh [ablation_group]
# Examples:
#   ./scripts/run_ablations.sh core      # Run core component ablations only
#   ./scripts/run_ablations.sh all       # Run all ablations
#   ./scripts/run_ablations.sh priority  # Run minimum viable paper experiments

set -e  # Exit on error

# ===========================
# Configuration
# ===========================
DATASET_PATH="../msp60k"
DEVICE="cuda:0"
BASE_DIR="ablation_results"
EPOCHS=30
BATCH_SIZE=128
LR=0.0003

# Create results directory
mkdir -p ${BASE_DIR}
mkdir -p ${BASE_DIR}/logs
mkdir -p ${BASE_DIR}/analysis

# ===========================
# Helper Functions
# ===========================

log_section() {
    echo ""
    echo "╔════════════════════════════════════════════════════════════════╗"
    echo "║  $1"
    echo "╚════════════════════════════════════════════════════════════════╝"
    echo ""
}

run_ablation() {
    local EXP_ID=$1
    local DESCRIPTION=$2
    shift 2
    local EXTRA_ARGS="$@"
    
    log_section "Running ${EXP_ID}: ${DESCRIPTION}"
    
    local CHECKPOINT="${EXP_ID}_seed42.pth"
    local TRAIN_LOG="${BASE_DIR}/logs/${EXP_ID}_train.log"
    local TEST_LOG="${BASE_DIR}/logs/${EXP_ID}_test.log"
    local ANALYSIS_DIR="${BASE_DIR}/analysis/${EXP_ID}"
    
    # Skip if already completed
    if [ -f "checkpoints/${CHECKPOINT}" ] && [ -f "${TEST_LOG}" ]; then
        echo "⚠️  ${EXP_ID} already completed, skipping..."
        return 0
    fi
    
    # Train
    echo "📊 Training ${EXP_ID}..."
    python train.py \
        --dataset-path ${DATASET_PATH} \
        --device ${DEVICE} \
        --checkpoint-name ${CHECKPOINT} \
        --epochs ${EPOCHS} \
        --batch-size ${BATCH_SIZE} \
        --lr ${LR} \
        ${EXTRA_ARGS} \
        > ${TRAIN_LOG} 2>&1
    
    if [ $? -ne 0 ]; then
        echo "❌ Training failed for ${EXP_ID}"
        return 1
    fi
    
    # Test
    echo "🧪 Testing ${EXP_ID}..."
    python test.py \
        --checkpoint checkpoints/${CHECKPOINT} \
        --dataset-path ${DATASET_PATH} \
        --device ${DEVICE} \
        > ${TEST_LOG} 2>&1
    
    if [ $? -ne 0 ]; then
        echo "❌ Testing failed for ${EXP_ID}"
        return 1
    fi
    
    # Analyze
    echo "📈 Analyzing ${EXP_ID}..."
    python scripts/analyze_attributes.py \
        --checkpoint checkpoints/${CHECKPOINT} \
        --dataset-path ${DATASET_PATH} \
        --device ${DEVICE} \
        --output-dir ${ANALYSIS_DIR} \
        >> ${TRAIN_LOG} 2>&1
    
    # Extract key metrics
    echo "✅ ${EXP_ID} completed successfully"
    grep -E "Unseen.*AUROC" ${TEST_LOG} || echo "  (metrics extraction failed)"
    echo ""
}

# ===========================
# Ablation Groups
# ===========================

run_core_ablations() {
    log_section "CORE COMPONENT ABLATIONS (A1.x)"
    
    run_ablation "A1.1" "Baseline (No Phase 3)" \
        --no-asymmetric-loss --no-pos-weight
    
    run_ablation "A1.2" "Baseline + Asymmetric Loss" \
        --no-pos-weight
    
    run_ablation "A1.5" "Full System (Default)" \
        # No extra args - uses defaults
    
    run_ablation "A1.9" "Full - No Pseudo Labels" \
        # Requires code modification: set pseudo_weight=0.0
        # --custom-pseudo-weight 0.0
}

run_loss_ablations() {
    log_section "LOSS FUNCTION ABLATIONS (A2.x)"
    
    # Note: A2.1-A2.6 require editing utils/losses.py gamma values
    # Run manually or create wrapper script
    
    run_ablation "A2.7" "Default Weights" \
        # align=0.5, pseudo=0.1, kl=0.01
    
    run_ablation "A2.8" "No Semantic Alignment" \
        # Requires: align_weight=0.0 in code
    
    run_ablation "A2.9" "No Pseudo Labels" \
        # Requires: pseudo_weight=0.0 in code
}

run_seed_robustness() {
    log_section "SEED ROBUSTNESS (A5.12-A5.16)"
    
    for SEED in 42 123 456 789 2024; do
        run_ablation "A5_seed${SEED}" "Full System Seed ${SEED}" \
            --seed ${SEED}
    done
}

run_baseline_comparisons() {
    log_section "BASELINE COMPARISONS (A6.x)"
    
    run_ablation "A6.7" "Standard EDL (MSE+var)" \
        --no-asymmetric-loss
    
    run_ablation "A6.8" "EDL + pos_weight" \
        --no-asymmetric-loss
        # This will use pos_weight since asymmetric is disabled
}

run_priority_experiments() {
    log_section "PRIORITY EXPERIMENTS (Minimum Viable Paper)"
    
    echo "Running core ablations..."
    run_core_ablations
    
    echo "Running seed robustness (5 seeds)..."
    run_seed_robustness
    
    echo "Running baseline comparisons..."
    run_baseline_comparisons
    
    log_section "Priority experiments complete!"
    echo "Next steps:"
    echo "1. Check results in ${BASE_DIR}/logs/"
    echo "2. Compare metrics across experiments"
    echo "3. Run extended ablations if needed"
}

run_all_ablations() {
    log_section "RUNNING ALL ABLATIONS (Full Paper)"
    
    run_core_ablations
    run_loss_ablations
    run_seed_robustness
    run_baseline_comparisons
    
    log_section "All ablations complete!"
}

# ===========================
# Results Summary
# ===========================

summarize_results() {
    log_section "ABLATION RESULTS SUMMARY"
    
    echo "| Exp ID | Unseen F1 | Unseen AUROC | Unseen mAP | Overall F1 |"
    echo "|--------|-----------|--------------|------------|------------|"
    
    for LOG in ${BASE_DIR}/logs/*_test.log; do
        if [ -f "$LOG" ]; then
            EXP_ID=$(basename ${LOG} _test.log)
            
            # Extract metrics (adjust grep patterns based on actual log format)
            UNSEEN_F1=$(grep "Unseen" ${LOG} | grep "F1" | awk '{print $4}' | head -1)
            UNSEEN_AUROC=$(grep "Unseen" ${LOG} | grep "AUROC" | awk '{print $4}' | head -1)
            UNSEEN_MAP=$(grep "Unseen" ${LOG} | grep "mAP" | awk '{print $4}' | head -1)
            OVERALL_F1=$(grep "Overall" ${LOG} | grep "F1" | awk '{print $4}' | head -1)
            
            echo "| ${EXP_ID} | ${UNSEEN_F1} | ${UNSEEN_AUROC} | ${UNSEEN_MAP} | ${OVERALL_F1} |"
        fi
    done
    
    echo ""
    echo "Detailed logs: ${BASE_DIR}/logs/"
    echo "Analysis plots: ${BASE_DIR}/analysis/"
}

# ===========================
# Main Entry Point
# ===========================

case "${1:-priority}" in
    core)
        run_core_ablations
        ;;
    loss)
        run_loss_ablations
        ;;
    seeds)
        run_seed_robustness
        ;;
    baseline)
        run_baseline_comparisons
        ;;
    priority)
        run_priority_experiments
        ;;
    all)
        run_all_ablations
        ;;
    summary)
        summarize_results
        ;;
    *)
        echo "Usage: $0 {core|loss|seeds|baseline|priority|all|summary}"
        echo ""
        echo "Options:"
        echo "  core      - Core component ablations (A1.x)"
        echo "  loss      - Loss function ablations (A2.x)"
        echo "  seeds     - Seed robustness (A5.12-16)"
        echo "  baseline  - Baseline comparisons (A6.x)"
        echo "  priority  - Minimum viable paper experiments"
        echo "  all       - Run all ablations"
        echo "  summary   - Generate results summary table"
        exit 1
        ;;
esac

# Generate summary at the end
if [ "${1}" != "summary" ]; then
    summarize_results
fi

echo ""
echo "✨ Ablation script complete!"
