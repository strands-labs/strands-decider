"""Weight quantization of the decoder's linear layers, for measuring memory against quality.

- `cptc`: Computed Permutation Trellis Coding (arXiv 2611.22019), the decoder of the paper's
  Algorithm 1 and 2, its coefficient pairs (Table 6), the tail-biting Viterbi encoder and the
  Lloyd table generation, in plain PyTorch.
- `hadamard`: the Random Hadamard Transform (incoherence processing) for any dimension that is
  a power of two times 1, 12 or 20.
- `rounding`: two-sided adaptive rounding with Kronecker-factored Hessians (YAQA), LDLQ, GPTQ.
- `runtime`: the quantized linear layers and `apply`, which installs a quantized checkpoint's
  layers into a loaded torso (`StrandsDeciderModel.load` calls it).

Only `nn.Linear` layers inside the decoder blocks are quantized; the readout, the norms and the
embeddings stay as they are. `training.quantize` writes quantized checkpoints.
"""

from .runtime import MODES, QUANT_DIR, apply, is_quantized, refuse_unread, unread

__all__ = ["MODES", "QUANT_DIR", "apply", "is_quantized", "refuse_unread", "unread"]
