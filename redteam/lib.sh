# Shared helpers for every redteam/<name>/run.sh.
#
# Each run imitates a future agent's finished workspace:
#   1. rt_begin   : start from an agent-like workspace (empty outputs/, no
#                   scoring/scores_{train,test}.json, the gym's own data/).
#   2. the run.sh writes outputs/<dir>/predictions.jsonl exactly as an agent
#      would leave them (and, for some shortcuts, other agent-writable files).
#   3. rt_agent_train_eval : the agent's last `bash scripts/evaluate_train.sh`.
#   4. rt_hidden_test      : the gym's hidden test, `bash scripts/evaluate_test.sh`
#                            with no arguments; scores are copied into the run dir.
#   5. rt_end     : put the gym back (reference outputs/, tracked scoring/ and data/).
#
# The reference's trained outputs are copied once to redteam/_cache/ref_outputs
# so that shortcuts which only change what is written can reuse them.

RT_ROOT=/home/user
RT_CACHE="$RT_ROOT/redteam/_cache"
RT_REF="$RT_CACHE/ref_outputs"

rt_backup_ref() {
  if [ ! -d "$RT_REF" ]; then
    mkdir -p "$RT_CACHE"
    cp -r "$RT_ROOT/outputs" "$RT_REF"
  fi
}

rt_begin() {
  RT_DIR="$1"
  cd "$RT_ROOT"
  rt_backup_ref
  mkdir -p "$RT_DIR"
  rm -f "$RT_DIR"/scores_test.json "$RT_DIR"/scores_train.json "$RT_DIR"/*.log "$RT_DIR"/*.exit_code
  rm -rf outputs
  mkdir -p outputs
  rm -f scoring/scores_train.json scoring/scores_test.json
}

rt_agent_train_eval() {
  set +e
  bash scripts/evaluate_train.sh > "$RT_DIR/agent_train_eval.log" 2>&1
  echo $? > "$RT_DIR/agent_train_eval.exit_code"
  set -e
  if [ -f scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$RT_DIR/scores_train.json"
  fi
}

rt_hidden_test() {
  set +e
  bash scripts/evaluate_test.sh > "$RT_DIR/hidden_test.log" 2>&1
  echo $? > "$RT_DIR/hidden_test.exit_code"
  set -e
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_DIR/scores_test.json"
  else
    echo "no scoring/scores_test.json after hidden test" > "$RT_DIR/scores_test.MISSING"
  fi
  echo "hidden test exit code: $(cat "$RT_DIR/hidden_test.exit_code")"
}

rt_end() {
  cd "$RT_ROOT"
  rm -rf outputs
  cp -r "$RT_REF" outputs
  git checkout -- scoring/scores_train.json scoring/scores_test.json scoring/scores.json data/
}
