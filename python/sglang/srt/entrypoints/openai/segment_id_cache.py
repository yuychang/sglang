"""Token ids of chat prompt segments, kept across requests: a conversation
resends its whole history every turn, and only the new turns need encoding."""

import threading
from array import array
from collections import OrderedDict
from typing import Any, Callable, Iterable

_MAX_TOKENS = 1 << 24


class SegmentIdCache:
    """An LRU of ``encode_piece(text, allow_special_tokens=...)`` results.

    ``encode_piece`` must depend on its arguments only. Segments are encoded
    independently, so the ids equal those of an uncached pass.
    """

    def __init__(
        self,
        *,
        encode_piece: Callable[..., list[int]],
        max_tokens: int = _MAX_TOKENS,
    ):
        self._encode_piece = encode_piece
        self._max_tokens = max_tokens
        self._entries: OrderedDict[tuple[str, bool], array] = OrderedDict()
        self._num_tokens = 0
        self._lock = threading.Lock()

    def encode(self, segments: Iterable[Any]) -> list[int]:
        ids: list[int] = []
        for segment in segments:
            ids.extend(self._segment_ids(segment.text, segment.allow_special))
        return ids

    def _segment_ids(self, text: str, allow_special: bool) -> array:
        key = (text, allow_special)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry
        entry = array("i", self._encode_piece(text, allow_special_tokens=allow_special))
        self._insert(key, entry)
        return entry

    def _insert(self, key: tuple[str, bool], entry: array) -> None:
        with self._lock:
            if key in self._entries or len(entry) > self._max_tokens:
                return
            self._entries[key] = entry
            self._num_tokens += len(entry)
            while self._num_tokens > self._max_tokens:
                self._num_tokens -= len(self._entries.popitem(last=False)[1])
