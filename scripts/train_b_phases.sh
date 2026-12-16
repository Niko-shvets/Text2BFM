#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
stage=${1:-train}
device=${BONES_DEVICE:-cuda:3}
python_bin=${BONES_PYTHON:-python}
base=${BONES_CHECKPOINT:-runs/latent_diffusion_b/best.pt}
vae=${BONES_VAE_DIR:-runs/vae_bones_m1}
manifest=${BONES_MANIFEST:-/home/jovyan/Metamotivo/updated/TextMetamotivo/data/textmetamotivo_streaming_cache/cache/cache_manifest_w05_phases_official_v2.jsonl}
fb=${BONES_FB_SOURCE:-/home/jovyan/Metamotivo/metamotivo-M-1}
case "$stage" in
  train|global|local|evaluate)
    output=${BONES_RUN_DIR:-runs/b_phase_pilot}
    steps=${BONES_PHASE_STEPS:-3000}
    modes=(global local)
    ;;
  distill|evaluate-distill)
    output=${BONES_RUN_DIR:-runs/b_phase_distill}
    steps=${BONES_PHASE_STEPS:-5000}
    modes=(student)
    ;;
  --help) echo "Usage: BONES_DEVICE=cuda:3 bash scripts/train_b_phases.sh [train|global|local|evaluate|distill|evaluate-distill]"; exit 0 ;;
  *) echo "Unknown stage. Run bash scripts/train_b_phases.sh --help" >&2; exit 2 ;;
esac

codec=(--fb-source "$fb" --vae-checkpoint "$vae/best.pt" --vae-config "$vae/vae_model_config.json"
       --device "$device" --text-device "${BONES_TEXT_DEVICE:-$device}")
text=()
if [[ -n ${BONES_LLM2VEC_BASE:-} ]]; then
  text+=(--llm2vec-base "$BONES_LLM2VEC_BASE")
fi
if [[ -n ${BONES_LLM2VEC_ADAPTER:-} ]]; then
  text+=(--llm2vec-adapter "$BONES_LLM2VEC_ADAPTER")
fi

if [[ "$stage" != evaluate && "$stage" != evaluate-distill ]]; then
  cache=()
  if [[ -n ${BONES_TEXT_CACHE:-} ]]; then
    cache=(--text-cache "$BONES_TEXT_CACHE")
  elif [[ -r runs/bones_llm2vec.safetensors ]]; then
    cache=(--text-cache runs/bones_llm2vec.safetensors)
  fi
  if [[ "$stage" == global || "$stage" == local ]]; then modes=("$stage"); fi
  for mode in "${modes[@]}"; do
    phase_args=(--phase-mode "$mode")
    if [[ "$mode" == student ]]; then
      phase_args=(--phase-mode local --phase-learning-rate 1e-4 --distill-weight 0.5)
    fi
    "$python_bin" -m tex2bfm.models.latent_diffusion.train \
      --init-checkpoint "$base" --cache-manifest "$manifest" "${phase_args[@]}" \
      "${codec[@]}" "${text[@]}" "${cache[@]}" --num-workers "${BONES_NUM_WORKERS:-4}" \
      --learning-rate 1e-5 --amp-dtype bfloat16 --batch-size 8 --accumulate 4 \
      --steps "$steps" --val-every 1000 --output-root "$output/$mode"
  done
  exit 0
fi

printf -v checkpoint 'ckpt_step_%09d.pt' "${BONES_PHASE_EVAL_STEP:-$steps}"
eval_dir="$output/eval_${checkpoint#ckpt_step_}"
eval_dir=${eval_dir%.pt}
phase_file=scripts/b_temporal_transfer_phases.json
common=(--free-only --prompts scripts/b_temporal_transfer_prompts.json --prompts scripts/b_phase_pilot_prompts.json
        --sample-seeds 81451 81452 81453 81454 81455 81456 --cfg 1 --prompt-steps 120 --inference-steps 50
        --video "${codec[@]}" "${text[@]}")
checkpoints=("$base")
for mode in "${modes[@]}"; do checkpoints+=("$output/$mode/$checkpoint"); done
for path in "${checkpoints[@]}"; do
  if [[ ! -r "$path" ]]; then echo "Missing checkpoint: $path" >&2; exit 1; fi
done
"$python_bin" -m tex2bfm.models.latent_diffusion.evaluate "${common[@]}" \
  --checkpoint "$base" --temporal-phases "$phase_file" --output-root "$eval_dir/base"
for mode in "${modes[@]}"; do
  "$python_bin" -m tex2bfm.models.latent_diffusion.evaluate "${common[@]}" \
    --checkpoint "$output/$mode/$checkpoint" --learned-phases "$phase_file" --output-root "$eval_dir/$mode"
done

"$python_bin" - "$eval_dir" "${modes[@]}" <<'PY'
import json
from pathlib import Path
import sys

from scripts.audit_b_quality import composition, read_run

root = Path(sys.argv[1])
_, base = read_run(root / "base")
exports = {"base": [r for r in base if not r["probe"].startswith("mix_")],
           "masked": [r for r in base if r["probe"].startswith("mix_") or len(r["expected_events"]) == 1]}
for mode in sys.argv[2:]:
    _, exports[mode] = read_run(root / mode)
comparison = {}
for mode, rows in exports.items():
    groups = {action: composition([r for r in rows if len(r["expected_events"]) == 2
                                   and any(e == action or e.startswith(action + "_") for e in r["expected_events"])])
              for action in ("walk", "walk_forward", "walk_backward", "turn")}
    singles = [r for r in rows if r["probe"] in ("gesture", "locomotion")]
    if singles:
        groups["single_actions"] = dict(clips=len(singles), success=sum(r["scores"]["measured_actions_ok"] for r in singles))
    comparison[mode] = groups
    print(mode, *(f"{name} strict {g['strict']}/{g['pairs']}" for name, g in groups.items() if "strict" in g))
(root / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
print(root / "comparison.json")
PY
