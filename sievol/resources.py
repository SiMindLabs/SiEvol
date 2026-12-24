"""Resource use and observed state across tools, independent of runtime names."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GoalSnapshot:
    """Completion flags in a fixed scope. Never serialize the scope or criteria."""

    scope: bytes
    completed: tuple[bool, ...]
    revision: int | None = None

    def compare(self, after, start, end, source):
        if (
            not after
            or not self.scope
            or self.scope != after.scope
            or not self.completed
            or len(self.completed) != len(after.completed)
            or any(type(v) is not bool for v in self.completed + after.completed)
            or (self.revision is None) != (after.revision is None)
        ):
            return None
        if self.revision is not None and (
            after.revision < self.revision
            or (after.revision == self.revision and self.completed != after.completed)
        ):
            return None
        gained = lost = 0
        for old, new in zip(self.completed, after.completed):
            gained += new and not old
            lost += old and not new
        if gained and lost:
            direction = "mixed"
        elif gained:
            direction = "progress"
        elif lost:
            direction = "regression"
        else:
            direction = "unchanged"
        return dict(
            source=source,
            from_seq=start,
            to_seq=end,
            direction=direction,
            newly_completed=gained,
            reopened=lost,
        )


@dataclass(frozen=True)
class Resource:
    """Ephemeral equality tokens. Only kind and event references leave this layer."""

    kind: str
    identity: bytes
    version: bytes | None = None
    goal: GoalSnapshot | None = None

    @property
    def key(self):
        return self.kind, self.identity


class ResourceHistory:
    """Track producers separately from version observations and causal claims."""

    def __init__(self):
        self.producers = {}
        self.versions = {}
        self.links = []
        self.changes = []
        self.conflicts = []

    def reset(self):
        self.producers.clear()
        self.versions.clear()

    def consume(self, resource, result_seq):
        producer = self.producers.get(resource.key)
        if producer is None:
            return
        seq, version, origin = producer
        edge = {
            "from_result_seq": seq,
            "to_result_seq": result_seq,
            "resource_type": resource.kind,
        }
        if resource.version is not None:
            if version is None:
                return
            if version != resource.version:
                self.conflicts.append(edge)
                return
            origin = "version_match"
        self.links.append({**edge, "evidence": origin})

    def observe_batch(self, batch):
        # Resolve all inputs against the previous snapshot. Parallel producers
        # of the same key invalidate it instead of winning by iteration order.
        pending = {}
        snapshots = {}
        for request, result in batch:
            match = request.match
            outputs = {}
            for resource in match.inputs:
                self.consume(resource, result.seq)
                if match.mutates:
                    outputs[resource.key] = None
                    if result.status == "no_error_reported":
                        outputs[resource.key] = (result.seq, None, "mutation_candidate")
            if result.status == "no_error_reported":
                for resource in result.outputs:
                    outputs[resource.key] = (
                        result.seq,
                        resource.version,
                        "output_match",
                    )
            if match.snapshot_kind is not None:
                kind = match.snapshot_kind
                # This operation reports the entire current set for a kind.
                # Null, failed or competing snapshots invalidate stale identities.
                snapshots[kind] = set(outputs) if kind not in snapshots else set()
            for key, value in outputs.items():
                pending[key] = value if key not in pending else None

        if snapshots:
            for key in self.producers.keys() | pending.keys():
                if key[0] in snapshots and key not in snapshots[key[0]]:
                    pending[key] = None

        for key, value in pending.items():
            if value is None:
                self.producers.pop(key, None)
                self.versions.pop(key, None)
                continue
            self.producers[key] = value
            seq, version, _ = value
            if version is None:
                continue
            if key in self.versions:
                old_seq, old_version = self.versions[key]
                self.changes.append(
                    {
                        "from_result_seq": old_seq,
                        "to_result_seq": seq,
                        "resource_type": key[0],
                        "state": "unchanged" if version == old_version else "changed",
                    }
                )
            self.versions[key] = seq, version
