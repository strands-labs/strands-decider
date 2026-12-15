"""``python -m strands_decider.vllm serve ...``: same as ``strands-decider serve-vllm``."""

from .cli import main  # pragma: no cover -- hit only by `python -m strands_decider.vllm`

if __name__ == "__main__":  # pragma: no cover
    main()
