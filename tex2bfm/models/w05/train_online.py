"""Train W05 from a manifest with one online text encoder."""

from tex2bfm.text.online import LLM2VEC_ADAPTER, LLM2VEC_BASE, QWEN, OnlineTextEncoder


def add_arguments(parser):
    parser.add_argument("--text-encoder", "--global-encoder", dest="text_encoder",
                        choices=("llm2vec", "qwen"), default="llm2vec")
    parser.add_argument("--qwen-model", default=QWEN, help="HF repository ID or local model directory")
    parser.add_argument("--qwen-device", help="Defaults to the generator device")
    parser.add_argument("--qwen-batch-size", type=int, default=8, help="Maximum captions per Qwen forward pass")
    parser.add_argument("--llm2vec-base", default=LLM2VEC_BASE)
    parser.add_argument("--llm2vec-adapter", default=LLM2VEC_ADAPTER)
    parser.add_argument("--llm2vec-device", help="Defaults to the generator device")
    parser.add_argument("--local-files-only", action="store_true")


def main(argv=None):
    from tex2bfm.models.w05.train import parse_args, run

    args = parse_args(manifest_only=True, add_arguments=add_arguments, argv=argv)
    encoder = OnlineTextEncoder(
        global_encoder=args.text_encoder, qwen_model=args.qwen_model, qwen_device=args.qwen_device or args.device,
        qwen_batch_size=args.qwen_batch_size, llm2vec_base=args.llm2vec_base,
        llm2vec_adapter=args.llm2vec_adapter, llm2vec_device=args.llm2vec_device or args.device,
        local_files_only=args.local_files_only,
    )
    run(args, text_encoder=encoder)


if __name__ == "__main__":
    main()
