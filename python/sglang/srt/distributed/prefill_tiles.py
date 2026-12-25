from contextvars import ContextVar
from functools import lru_cache

import torch
import torch.distributed as dist

TILE = 12288
SHARD = TILE // 8
attention_start = ContextVar('attention_start', default=None)


def project_shard(project, inputs, start):
    offset = start % SHARD
    if start >= TILE:
        return project(inputs)
    padded = torch.nn.functional.pad(inputs, (0, 0, offset, -(offset + len(inputs)) % SHARD))
    results = [project(block) for block in padded.split(SHARD)]
    return torch.cat(results)[offset:offset + len(inputs)]


@lru_cache(maxsize=1024)
def redistribution(height, rank, world):
    widths = TILE // world, (height - TILE) // world
    rows = height // world
    sends = [0] * world
    receives = [0] * world
    pieces = []
    for start, width in zip((0, TILE), widths):
        for peer in range(world):
            left = max(start + rank * width, peer * rows)
            right = min(start + (rank + 1) * width, (peer + 1) * rows)
            sends[peer] += max(0, right - left)
            left = max(start + peer * width, rank * rows)
            right = min(start + (peer + 1) * width, (rank + 1) * rows)
            if right > left:
                pieces.append((peer, receives[peer], right - left))
                receives[peer] += right - left
    order = [(sum(receives[:peer]) + offset, size) for peer, offset, size in pieces]
    return sends, receives, order if order != sorted(order) else ()


def reduce_scatter_tiles(group, output, inputs):
    world = group.world_size
    sends, receives, order = redistribution(len(inputs), group.rank_in_group, world)
    local = torch.empty_like(output)
    for part, values in zip(local.split(TILE // world), inputs.split(TILE)):
        group.reduce_scatter_tensor(part, values)
    target = torch.empty_like(output) if order else output
    dist.all_to_all_single(target, local, receives, sends, group=group.device_group)
    if order:
        torch.cat([target.narrow(0, offset, size) for offset, size in order], out=output)
