#!/bin/bash
# Kill a 1.5B R-REBEL run right after its first full checkpoint, restart it, and
# check that it resumed (with the reference re-synced) and finished.
R=/scratch/ad11/prompt_opt/outputs/mo_llm/runs/m_smoke_resume
rm -rf "$R"
ARGS="--algo rrebel --policy 1.5b --run m_smoke_resume --steps 8 --prompts_per_step 8 --save_steps 2 --rrebel_lag 2"
python -m mo_llm.train $ARGS & P=$!
until [ -f "$R/checkpoint-2/trainer_state.json" ]; do sleep 5; kill -0 $P 2>/dev/null || { echo "RESUME_SMOKE FAIL: died before checkpoint"; exit 1; }; done
kill -9 $P; wait $P; pkill -9 -f "run m_smoke_resume" ; sleep 10; [ -f "$R/final/model.safetensors" ] && { echo "RESUME_SMOKE FAIL: finished before kill"; exit 1; }; echo "killed after checkpoint-2"
python -m mo_llm.train $ARGS 2>&1 | tee "$R.resume.log" | grep -E "resuming from|re-synced|Error|error" 
grep -q "resuming from" "$R.resume.log" && grep -q "re-synced" "$R.resume.log" && [ -f "$R/final/model.safetensors" ] && ! ls -d "$R"/checkpoint-* 2>/dev/null \
    && echo "RESUME_SMOKE OK" || { echo "RESUME_SMOKE FAIL"; exit 1; }
