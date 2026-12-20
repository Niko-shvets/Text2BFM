#!/usr/bin/env bash
# Run from a checkout. All settings can be overridden with the trainer's CLI flags.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
stage=${1:-motion}
encoder=${2:-both}
case "$stage" in
  motion|plan|evaluate) ;;
  *) echo "Usage: bash tex2bfm/models/generator/run.sh motion|plan|evaluate llm2vec_qwen|llm2vec|both [flags]" >&2; exit 2 ;;
esac
case "$encoder" in
  both) variants=(llm2vec_qwen llm2vec) ;;
  llm2vec|llm2vec_qwen) variants=("$encoder") ;;
  *) echo "Unknown encoder: $encoder" >&2; exit 2 ;;
esac
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi

root=${G_RUN_DIR:-runs/generator}
vae=${BONES_VAE_DIR:-runs/vae_bones_m1}
device=${BONES_DEVICE:-cuda:0}
codec=(--fb-source "${BONES_FB_SOURCE:-assets/fb}" --vae-config "$vae/vae_model_config.json"
       --vae-checkpoint "$vae/best.pt")
for variant in "${variants[@]}"; do
  out="$root/$variant"
  if [[ "$stage" == evaluate ]]; then
    "${BONES_PYTHON:-python}" -m tex2bfm.models.generator.evaluate --device "$device" "${codec[@]}" \
      --checkpoint "$out/motion/best.pt" --plan-checkpoint "$out/plan/best.pt" \
      --prompts scripts/b_quality_probes.json --output-root "$out/eval" "$@"
    continue
  fi
  extra=()
  if [[ "$stage" == motion ]]; then
    extra+=("${codec[@]}")
    if [[ "${G_WARM_START:-0}" == 1 ]]; then
      if [[ "$variant" == llm2vec_qwen ]]; then
        extra+=(--init-checkpoint "${G_CROSS_CHECKPOINT:-runs/flow_cross_b/best.pt}")
      else
        extra+=(--init-checkpoint "${G_FLOW_CHECKPOINT:-runs/latent_flow_b/best.pt}")
      fi
    fi
  fi
  "${BONES_PYTHON:-python}" -m tex2bfm.models.generator.train --device "$device" --stage "$stage" --encoder "$variant" \
    --cache-manifest "${BONES_MANIFEST:-assets/bones/cache_manifest_w05_phases_official_v2.jsonl}" \
    --text-cache "${G_TEXT_CACHE:-$root/llm2vec.safetensors}" --plan-cache "${G_PLAN_CACHE:-$root/geometry}" \
    --output-root "$out/$stage" "${extra[@]}" "$@"
done
