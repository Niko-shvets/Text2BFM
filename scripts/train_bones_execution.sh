#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"

stage=${1:-all}
train_python=${BONES_PYTHON:-python}
device=${BONES_DEVICE:-cuda:3}
text_device=${BONES_TEXT_DEVICE:-$device}
workers=${BONES_NUM_WORKERS:-4}
run_dir=${BONES_RUN_DIR:-runs/bones_execution_scratch}
manifest=${BONES_MANIFEST:-/home/jovyan/Metamotivo/updated/TextMetamotivo/data/textmetamotivo_streaming_cache/cache/cache_manifest_w05_phases_official_v2.jsonl}
fb_source=${BONES_FB_SOURCE:-/home/jovyan/Metamotivo/metamotivo-M-1}
text_cache=${BONES_TEXT_CACHE:-$run_dir/llm2vec.safetensors}

case "$stage" in
  all|vae|diffusion|rollouts|surrogate|probe|diffusion_r|adapter|evaluate) ;;
  *) printf 'Usage: %s [all|vae|diffusion|rollouts|surrogate|probe|diffusion_r|adapter|evaluate]\n' "$0" >&2; exit 2 ;;
esac

for path in "$manifest" "$fb_source/config.json" "$fb_source/model.safetensors"; do
  if [[ ! -r "$path" ]]; then
    printf 'Missing required training input: %s\n' "$path" >&2
    exit 1
  fi
done

codec=(--fb-source "$fb_source" --vae-checkpoint "$run_dir/vae/best.pt"
       --vae-config "$run_dir/vae/vae_model_config.json" --device "$device")
base="$run_dir/diffusion/best.pt"
surrogate="$run_dir/surrogate/best.pt"
text=(--text-device "$text_device")
if [[ -n ${BONES_LLM2VEC_BASE:-} ]]; then
  text+=(--llm2vec-base "$BONES_LLM2VEC_BASE")
fi
if [[ -n ${BONES_LLM2VEC_ADAPTER:-} ]]; then
  text+=(--llm2vec-adapter "$BONES_LLM2VEC_ADAPTER")
fi

if [[ "$stage" == all || "$stage" == vae ]]; then
  "$train_python" -m tex2bfm.models.vae.train --mode scratch --best-only \
    --cache-manifest "$manifest" --fb-source "$fb_source" --device "$device" \
    --steps "${BONES_VAE_STEPS:-50000}" --batch-size 32 --num-workers "$workers" \
    --output-root "$run_dir/vae"
fi

if [[ "$stage" == all || "$stage" == diffusion ]]; then
  "$train_python" -m tex2bfm.models.latent_diffusion.train --best-only \
    --config tex2bfm/models/latent_diffusion/config_b_large.json --cache-manifest "$manifest" \
    "${codec[@]}" "${text[@]}" --text-cache "$text_cache" --num-workers "$workers" \
    --batch-size 16 --accumulate 8 --steps "${BONES_DIFFUSION_STEPS:-200000}" --val-every 5000 \
    --output-root "$run_dir/diffusion"
fi

if [[ "$stage" == all || "$stage" == rollouts ]]; then
  "$train_python" -m tex2bfm.models.latent_diffusion.collect_rollouts \
    --checkpoint "$base" --cache-manifest "$manifest" "${codec[@]}" --text-cache "$text_cache" \
    --limit "${BONES_REPLAY_CLIPS:-8192}" --batch-size 16 --cfg 1 --inference-steps 50 --step-rms 0.05 \
    --output-root "$run_dir/rollouts"
fi

if [[ "$stage" == all || "$stage" == surrogate ]]; then
  "$train_python" -m tex2bfm.models.rollout_surrogate.train \
    --rollout-dir "$run_dir/rollouts" --output-root "$run_dir/surrogate" \
    --device "$device" --num-workers "$workers" --batch-size 16 --width 512 --depth 7 \
    --attention-layers 6 --attention-heads 8 --epochs "${BONES_SURROGATE_EPOCHS:-50}"
fi

if [[ "$stage" == all || "$stage" == probe ]]; then
  "$train_python" -m tex2bfm.evaluation.surrogate_gradient --latent-diffusion \
    --generator-checkpoint "$base" --reference-model "$surrogate" --cache-manifest "$manifest" \
    "${codec[@]}" "${text[@]}" --limit 64 --cfg 1 --inference-steps 50 --step-rms 0.05 \
    --output-root "$run_dir/gradient_probe"
fi

if [[ "$stage" == all || "$stage" == diffusion_r ]]; then
  "$train_python" -m tex2bfm.models.latent_diffusion.train --best-only \
    --init-checkpoint "$base" --reference-model "$surrogate" --cache-manifest "$manifest" \
    "${codec[@]}" "${text[@]}" --text-cache "$text_cache" --num-workers "$workers" \
    --batch-size 16 --accumulate 8 --learning-rate 1e-5 \
    --steps "${BONES_REFERENCE_STEPS:-20000}" --val-every 1000 --reference-loss-weight 0.1 \
    --output-root "$run_dir/diffusion_r"
fi

if [[ "$stage" == adapter ]]; then
  "$train_python" -m tex2bfm.models.latent_diffusion.train_adapter \
    --generator-checkpoint "$base" --reference-model "$surrogate" --cache-manifest "$manifest" \
    "${codec[@]}" "${text[@]}" --train-clips 1024 --val-clips 64 --epochs "${BONES_ADAPTER_EPOCHS:-15}" \
    --cfg 1 --inference-steps 50 --step-rms 0.05 --output-root "$run_dir/adapter"
fi

if [[ "$stage" == all || "$stage" == evaluate ]]; then
  evaluation=(--free-only --sample-seeds 46021 46022 46023
              --cfg 1 --prompt-steps 120 --inference-steps 50 "${codec[@]}" "${text[@]}")
  "$train_python" -m tex2bfm.models.latent_diffusion.evaluate "${evaluation[@]}" --checkpoint "$base" \
    --output-root "$run_dir/eval_base"
  "$train_python" -m tex2bfm.models.latent_diffusion.evaluate "${evaluation[@]}" \
    --checkpoint "$run_dir/diffusion_r/best.pt" --output-root "$run_dir/eval_diffusion_r"
fi
