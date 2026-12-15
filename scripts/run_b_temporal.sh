#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
device=${BONES_DEVICE:-cuda:0}
output=${BONES_RUN_DIR:-runs/b_temporal_$(date +%Y%m%d_%H%M%S)}
vae=${BONES_VAE_DIR:-runs/vae_bones_m1}
python_bin=${BONES_PYTHON:-python}
if (( $# )); then
  echo "Usage: BONES_DEVICE=cuda:0 bash scripts/run_b_temporal.sh"
  echo "Optional settings: BONES_RUN_DIR BONES_CHECKPOINT BONES_FB_SOURCE BONES_VAE_DIR BONES_TEXT_DEVICE BONES_PYTHON BONES_LLM2VEC_BASE BONES_LLM2VEC_ADAPTER"
  [[ $1 == --help ]]
  exit
fi
text_args=()
if [[ -n ${BONES_LLM2VEC_BASE:-} ]]; then
  text_args+=(--llm2vec-base "$BONES_LLM2VEC_BASE")
fi
if [[ -n ${BONES_LLM2VEC_ADAPTER:-} ]]; then
  text_args+=(--llm2vec-adapter "$BONES_LLM2VEC_ADAPTER")
fi

"$python_bin" -m tex2bfm.models.latent_diffusion.evaluate \
  --checkpoint "${BONES_CHECKPOINT:-runs/latent_diffusion_b/best.pt}" \
  --fb-source "${BONES_FB_SOURCE:-/home/jovyan/Metamotivo/metamotivo-M-1}" \
  --vae-checkpoint "$vae/best.pt" --vae-config "$vae/vae_model_config.json" \
  --free-only --temporal-suite --prompts scripts/b_quality_probes.json \
  --sample-seeds 12345 23456 34567 46021 46022 46023 \
  --prompt-steps 120 --inference-steps 50 --cfg 1 --video \
  --device "$device" --text-device "${BONES_TEXT_DEVICE:-$device}" \
  --output-root "$output" "${text_args[@]}"

"$python_bin" -m scripts.audit_b_quality "$output" > "$output/quality.json"
"$python_bin" - "$output/quality.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    groups = json.load(f)["templates"]
for label, name in zip("ABCD", ("plain", "bones", "mix", "reverse")):
    g = groups[name]
    print(f"{label} {name:8}  both actions {g['both_actions']}/{g['pairs']}  strict {g['strict']}/{g['pairs']}")
print(f"D reversed order {groups['reverse']['strict_reversed']}/{groups['reverse']['pairs']}")
print(sys.argv[1])
PY
