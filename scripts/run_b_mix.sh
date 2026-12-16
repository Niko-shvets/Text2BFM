#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# == 0 )) || [[ $1 == --help ]]; then
  echo 'Usage: bash scripts/run_b_mix.sh "Motion prompt" [--horizon 120] [--seed 12345] [--mix-plan plan.json]'
  exit 0
fi

prompt=$1
shift
device=${BONES_DEVICE:-cuda:0}
vae=${BONES_VAE_DIR:-runs/vae_bones_m1}
output=${BONES_RUN_DIR:-runs/b_mix_$(date +%Y%m%d_%H%M%S)}
options=(--mix)
for arg in "$@"; do
  if [[ $arg == --mix-plan || $arg == --mix-plan=* ]]; then options=(); fi
done
if [[ -n ${BONES_LLM2VEC_BASE:-} ]]; then
  options+=(--llm2vec-base "$BONES_LLM2VEC_BASE")
fi
if [[ -n ${BONES_LLM2VEC_ADAPTER:-} ]]; then
  options+=(--llm2vec-adapter "$BONES_LLM2VEC_ADAPTER")
fi

"${BONES_PYTHON:-python}" -m tex2bfm.models.latent_diffusion.inference \
  --checkpoint "${BONES_CHECKPOINT:-runs/latent_diffusion_b/best.pt}" \
  --fb-source "${BONES_FB_SOURCE:-/home/jovyan/Metamotivo/metamotivo-M-1}" \
  --vae-checkpoint "$vae/best.pt" --vae-config "$vae/vae_model_config.json" \
  --device "$device" --text-device "${BONES_TEXT_DEVICE:-$device}" \
  --prompt "$prompt" --cfg 1 --inference-steps 50 --video \
  --output "$output/motion.npz" "${options[@]}" "$@"
