#!/usr/bin/env bash
# Full CC4 explainability analysis. Run from cc4-optimized-explained repository root.
# Usage:
#   bash run_cc4_explainability_full.sh heuristic
#   bash run_cc4_explainability_full.sh marl
# Optional environment overrides:
#   PYTHON=/path/to/python EPISODES=100 SEEDS=20 STEPS=500 RUN_MIXED=1
#   CC4_WEIGHTS_DIR=/absolute/path/to/marl_run_02  (optional, MARL only)
set -euo pipefail

MODEL="${1:-}"
if [[ "$MODEL" != "heuristic" && "$MODEL" != "marl" ]]; then
  echo 'Usage: bash run_cc4_explainability_full.sh heuristic|marl' >&2
  exit 2
fi
if [[ ! -f explain.py || ! -f explainability/harness.py ]]; then
  echo 'Run this script from the cc4-optimized-explained repository root.' >&2
  exit 2
fi
PY="${PYTHON:-python}"
EPISODES="${EPISODES:-100}"
SEEDS="${SEEDS:-20}"
STEPS="${STEPS:-500}"
BASE_SEED="${BASE_SEED:-1337}"
RUN_MIXED="${RUN_MIXED:-1}"
SHAP_STEP_STRIDE="${SHAP_STEP_STRIDE:-5}"
SHAP_MAX_ROWS="${SHAP_MAX_ROWS:-2000}"
SHAP_BACKGROUND="${SHAP_BACKGROUND:-100}"
SHAP_EXPLAIN="${SHAP_EXPLAIN:-250}"

export CYBORG_PHASE_REWARD_MODE=default
export CYBORG_REWARD_BLUE=0
# Suppress unsolicited global reward JSONL except in component Shapley,
# where that command temporarily overrides the path with a private file.
export CYBORG_REWARD_LOG_PATH=/dev/null

if [[ "$MODEL" == heuristic ]]; then
  AGENT=heuristic_v11b
  BACKEND=heuristic
  EXPLAIN_ARGS=(--agent heuristic_v11b)
  export CC4_HEURISTIC_VARIANT=v11b
  if ! grep -Eq 'CC4_HEURISTIC_VARIANT|submission_v11b' explainability/harness.py; then
    echo 'ERROR: explainability/harness.py still loads submission_v11a.' >&2
    echo 'Apply cc4_explainability_v11b_selector_fix.py --apply first.' >&2
    exit 2
  fi
else
  AGENT=marl_run_02
  BACKEND=marl
  # The root submission.py loads these five policy checkpoint files.
  # Do not use --agent marl_run_02 here: its registry entry overrides
  # a custom CC4_WEIGHTS_DIR with weights/marl_run_02.
  EXPLAIN_ARGS=(--submission-path "$PWD" --non-heuristic)
  export CC4_WEIGHTS_DIR="${CC4_WEIGHTS_DIR:-$PWD/weights/marl_run_02}"
  echo "MARL submission: $PWD/submission.py"
  echo "MARL checkpoints: $CC4_WEIGHTS_DIR"
  for i in 0 1 2 3 4; do
    if [[ ! -s "$CC4_WEIGHTS_DIR/gnn_ppo-${i}.pt" ]]; then
      echo "Missing: $CC4_WEIGHTS_DIR/gnn_ppo-${i}.pt" >&2
      exit 2
    fi
  done
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LABEL="${AGENT}_explain_${STAMP}"
OUT_BASE="Results/explainability_full"
RUN_DIR="$OUT_BASE/$LABEL"
TEAM_DIR="explainability/results/$LABEL"
if [[ -e "$RUN_DIR" || -e "$TEAM_DIR" ]]; then
  echo "Output directory already exists: $LABEL" >&2
  exit 2
fi
mkdir -p "$RUN_DIR" "$TEAM_DIR"
PROFILES=(fsm_default stealth_pivot lateral_spread impact_rush deception_aware discovery)

# 1. Action decomposition, full per-step reward logging, and feature SHAP.
#    Six profiles * EPISODES, using the same fixed seed for both policies.
echo "[1/5] Policy traces + reward components + SHAP: $AGENT"
"$PY" -u explain.py \
  "${EXPLAIN_ARGS[@]}" \
  --mode sweep \
  --max-eps "$EPISODES" \
  --episode-length "$STEPS" \
  --seed "$BASE_SEED" \
  --phase_reward_mode default \
  --shap \
  --shap-episode-stride 1 \
  --shap-step-stride "$SHAP_STEP_STRIDE" \
  --shap-max-rows-per-profile "$SHAP_MAX_ROWS" \
  --shap-background-samples "$SHAP_BACKGROUND" \
  --shap-explain-samples "$SHAP_EXPLAIN" \
  --output "$OUT_BASE" \
  --run-label "$LABEL" 2>&1 | tee "$TEAM_DIR/explain.log"

# Optional extra 100-episode mixed evaluation: no SHAP because rare profiles
# can be represented by only a few episodes in the mixture.
if [[ "$RUN_MIXED" == 1 ]]; then
  echo "[mixed] Additional mixed-strategy action/reward logs: $AGENT"
  "$PY" -u explain.py \
    "${EXPLAIN_ARGS[@]}" \
    --mode single \
    --strategy mixture \
    --max-eps "$EPISODES" \
    --episode-length "$STEPS" \
    --seed "$BASE_SEED" \
    --phase_reward_mode default \
    --output "$OUT_BASE" \
    --run-label "${LABEL}_mixed" 2>&1 | tee "$TEAM_DIR/mixed.log"
fi

# 2. Full coalition Shapley analysis, interaction CIs, Holm correction.
# 3. Paired communication ablation (ON/CONTENT/EMPTY).
# 4. Reward-component Shapley (another complete set of 32 coalitions).
# 5. Preserve plots per model AND profile (plot scripts overwrite common names).
for PROFILE in "${PROFILES[@]}"; do
  DIR="$TEAM_DIR/$PROFILE"
  mkdir -p "$DIR"
  echo "[2/5] Shapley: $AGENT / $PROFILE"
  "$PY" -u explainability/shapley.py \
    --backend "$BACKEND" --profile "$PROFILE" \
    --steps "$STEPS" --seeds "$SEEDS" --base-seed "$BASE_SEED" \
    --out "$DIR/shapley.json" 2>&1 | tee "$DIR/shapley.log"
  "$PY" explainability/shapley_interactions.py "$DIR/shapley.json" > "$DIR/interactions.txt"
  "$PY" explainability/shapley_bootstrap.py "$DIR/shapley.json" 5000 > "$DIR/bootstrap.txt"
  "$PY" explainability/interaction_multiplicity.py "$DIR/shapley.json" 5000 > "$DIR/holm.txt"

  echo "[3/5] Communication ablation: $AGENT / $PROFILE"
  "$PY" -u explainability/comms_ablation.py \
    --backend "$BACKEND" --profile "$PROFILE" \
    --steps "$STEPS" --seeds "$SEEDS" --base-seed "$BASE_SEED" \
    --out "$DIR/comms.json" 2>&1 | tee "$DIR/comms.log"

  echo "[4/5] Reward-component Shapley: $AGENT / $PROFILE"
  "$PY" -u explainability/shapley_components.py \
    --backend "$BACKEND" --profile "$PROFILE" \
    --steps "$STEPS" --seeds "$SEEDS" --base-seed "$BASE_SEED" \
    --out "$DIR/shapley_components.json" 2>&1 | tee "$DIR/components.log"

  echo "[5/5] Figures: $AGENT / $PROFILE"
  "$PY" explainability/plot_figures.py \
    --shapley "$DIR/shapley.json" --comms "$DIR/comms.json" > "$DIR/figures.log"
  "$PY" explainability/plot_components.py "$DIR/shapley_components.json" >> "$DIR/figures.log"
  for PLOT in shapley interaction ablation shapley_components; do
    cp "explainability/figures/$PLOT.pdf" "$DIR/$PLOT.pdf"
    cp "explainability/figures/$PLOT.png" "$DIR/$PLOT.png"
  done
done

"$PY" explainability/comms_stats.py "$TEAM_DIR"/*/comms.json > "$TEAM_DIR/comms_stats.txt"
cat > "$TEAM_DIR/manifest.txt" <<EOF
model=$AGENT
backend=$BACKEND
profiles=${PROFILES[*]}
seed=$BASE_SEED
steps=$STEPS
episodes_per_profile=$EPISODES
coalition_seeds=$SEEDS
shap_step_stride=$SHAP_STEP_STRIDE
shap_max_rows_per_profile=$SHAP_MAX_ROWS
run_mixed=$RUN_MIXED
observation_environment=$(git rev-parse HEAD 2>/dev/null || echo unknown)
policy_traces=$RUN_DIR
mixed_traces=${RUN_DIR}_mixed
EOF
printf '\nDONE: %s\nPolicy outputs: %s\nTeam outputs:   %s\n' "$AGENT" "$RUN_DIR" "$TEAM_DIR"
