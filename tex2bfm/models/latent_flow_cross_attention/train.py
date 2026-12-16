"""Train latent flow with global LLM2Vec vectors and cached Bones Qwen tokens."""

from pathlib import Path

import h5py

from tex2bfm.models.latent_flow_matching.train import parse_training_args, run as run_flow, train_flow, training_parser
from tex2bfm.text.online import QWEN
from .model import CHECKPOINT_FORMAT, CrossAttentionConfig, CrossAttentionFlow


def train_cross_attention(args, model_config, training, device, schema, train, val, hashes, started):
    shards = set()
    for dataset in (train, val):
        for record in dataset.records:
            if not record.text.strip():
                raise ValueError(f"{record.record_id}: LLM2Vec requires a nonempty caption")
            shards.add(dataset.cache_dir / record.shard)
    for path in sorted(shards):
        with h5py.File(path, "r") as shard:
            if shard["ctxt_values"].shape[1:] != (model_config.token_dim,):
                raise ValueError(f"{path}: expected Qwen token width {model_config.token_dim}")
    train_flow(args, model_config, training, device, schema, train, val, hashes, started,
               model_class=CrossAttentionFlow, checkpoint_format=CHECKPOINT_FORMAT,
               metadata={"qwen_model": args.qwen_model})


def parse_args(argv=None):
    parser = training_parser(__doc__)
    parser.add_argument("--qwen-model", default=QWEN,
                        help="Qwen snapshot used to build the shard tokens, recorded for inference")
    return parse_training_args(parser, argv, Path(__file__).with_name("config.json"), CrossAttentionConfig)


def run(args, model_config, training):
    run_flow(args, model_config, training, trainer=train_cross_attention, include_text_features=True)


def main(argv=None):
    run(*parse_args(argv))


if __name__ == "__main__":
    main()
