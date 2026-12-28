import msgspec
import torch


class PreOProj(msgspec.Struct, frozen=True):
    """An attention a monokernel plugin ran up to o_proj's input in one launch: ``core``
    [rows, heads * v_head_dim] has V absorbed and the output gate applied. It tells the MLA
    core what the backend returned; o_proj itself is handed the plain tensor."""

    core: torch.Tensor
