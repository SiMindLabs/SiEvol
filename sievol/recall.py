"""Host-bound experience lookup. Only expose recall_experience to the caller."""

from copy import deepcopy
import re
from uuid import uuid4
from time import monotonic_ns


class ExperienceTool:
    """One host decision point. The host owns the backend, source and local audit sink."""

    def __init__(self, *, lookup, source, context_id, record):
        if source not in ("model", "harness", "manual"):
            raise ValueError("invalid query source")
        if not isinstance(context_id, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", context_id
        ):
            raise ValueError("expected opaque context identity")
        self.lookup = lookup
        self.source = source
        self.context_id = context_id
        self.record = record
        self._queries = {}

    def recall_experience(self, goal, question, proposed_action=None):
        """Use normalized subject, prediction and optional operation tags."""
        for tag in (goal, question) + (
            () if proposed_action is None else (proposed_action,)
        ):
            if not isinstance(tag, str) or not re.fullmatch(
                r"[a-z][a-z0-9_]{0,95}", tag
            ):
                raise ValueError("expected a normalized role")
        query_id = uuid4().hex
        started = monotonic_ns()
        try:
            result = self.lookup(goal, question, proposed_action)
        except OSError:
            result = dict(status="unavailable", candidates=[])
        receipt = dict(
            query_id=query_id,
            context_id=self.context_id,
            source=self.source,
            goal=goal,
            question=question,
            proposed_action=proposed_action,
            status=result["status"],
            duration_ns=monotonic_ns() - started,
            returned=[c["reference"] for c in result["candidates"]],
            training_eligible=False,
        )
        self.record(deepcopy(receipt))
        self._queries[query_id] = receipt
        return dict(query_id=query_id, **result)

    def delivery(self, query_id, *, delivered, applied=(), declined=()):
        """Record only confirmed delivery and explicit choices, never infer adoption."""
        receipt = self._queries[query_id]
        if "delivered" in receipt:
            raise ValueError("already recorded")
        seen, yes, no = set(delivered), set(applied), set(declined)
        if not seen.issubset(receipt["returned"]) or not (yes | no) <= seen or yes & no:
            raise ValueError("inconsistent experience receipt")
        update = dict(
            receipt, delivered=sorted(seen), applied=sorted(yes), declined=sorted(no)
        )
        self.record(deepcopy(update))
        self._queries[query_id] = update
