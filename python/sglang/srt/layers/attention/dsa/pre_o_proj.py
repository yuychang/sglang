import msgspec
import torch


class PreOProj(msgspec.Struct, frozen=True):
    """o_proj's input [rows, heads * v_head_dim], V absorbed and the output gate applied: what
    a monokernel plugin returns for an attention it ran up to there in one launch."""

    core: torch.Tensor
