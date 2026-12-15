#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
device=${BONES_DEVICE:-cuda:0}
vae=${BONES_VAE_DIR:-runs/vae_bones_m1}
python_bin=${BONES_PYTHON:-python}
usage() {
  echo "Usage: BONES_DEVICE=cuda:0 bash scripts/run_b_temporal.sh [--transfer]"
  echo "Optional settings: BONES_RUN_DIR BONES_CHECKPOINT BONES_FB_SOURCE BONES_VAE_DIR BONES_TEXT_DEVICE BONES_PYTHON BONES_LLM2VEC_BASE BONES_LLM2VEC_ADAPTER"
}
if (( $# > 1 )); then usage >&2; exit 2; fi
case ${1:-} in
  "")
    run_name=b_temporal
    suite_args=(--temporal-suite --prompts scripts/b_quality_probes.json)
    seeds=(12345 23456 34567 46021 46022 46023)
    ;;
  --transfer)
    run_name=b_temporal_transfer
    suite_args=(--prompts scripts/b_temporal_transfer_prompts.json
                --temporal-phases scripts/b_temporal_transfer_phases.json)
    seeds=(58317 69241 70493)
    ;;
  --help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
output=${BONES_RUN_DIR:-runs/${run_name}_$(date +%Y%m%d_%H%M%S)}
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
  --free-only "${suite_args[@]}" --sample-seeds "${seeds[@]}" \
  --prompt-steps 120 --inference-steps 50 --cfg 1 --video \
  --device "$device" --text-device "${BONES_TEXT_DEVICE:-$device}" \
  --output-root "$output" "${text_args[@]}"

"$python_bin" -m scripts.audit_b_quality "$output" > "$output/quality.json"
"$python_bin" - "$output/quality.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    quality = json.load(f)
groups = quality["templates"]
for name, label in (("plain", "A"), ("bones", "B"), ("mix", "C"), ("reverse", "D")):
    if name in groups:
        g = groups[name]
        print(f"{label} {name:8}  both actions {g['both_actions']}/{g['pairs']}  strict {g['strict']}/{g['pairs']}")
if "reverse" in groups:
    print(f"D reversed order {groups['reverse']['strict_reversed']}/{groups['reverse']['pairs']}")
if "paired_temporal" in quality:
    paired = quality["paired_temporal"]
    print(f"Strict only in C: {paired['c_only']}, only in A: {paired['a_only']}")
    for name, row in paired["by_probe"].items():
        print(f"{name:34} A {row['a_strict']}/{row['pairs']}  C {row['c_strict']}/{row['pairs']}")
print(sys.argv[1])
PY
