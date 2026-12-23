"""Read and identify trace-bound JSON evidence without exposing its contents."""

import hashlib
import json


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field in evidence")
    return fields


def read_evidence(path):
    document = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
    )
    if not isinstance(document, dict):
        raise ValueError("expected an evidence document")
    return document


def reject_constant(_):
    raise ValueError("non-JSON number")


def digest(document) -> bytes:
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).digest()


def document_id(document):
    return "sha256:" + digest(document).hex()
