"""v9: per-rank sharded lazy manifests (see train.py --v9-rank-shard)."""
import gzip
import json

from lhotse.lazy import LazyManifestIterator
from lhotse.serialization import deserialize_item


class RankShardManifest(LazyManifestIterator):
    """Lines rank, rank + world_size, ... of a JSONL(.gz) manifest; the other lines are not parsed."""

    def __init__(self, path, rank: int, world_size: int) -> None:
        super().__init__(path)
        self.rank, self.world_size = rank, world_size

    def __iter__(self):
        p = str(self.path)
        f = gzip.open(p, "rt") if p.endswith(".gz") else open(p)
        with f:
            for i, line in enumerate(f):
                if i % self.world_size == self.rank:
                    yield deserialize_item(json.loads(line))

    def __len__(self) -> int:
        raise TypeError("RankShardManifest has no length")
