"""Edits to paired assistant and tool events in synthetic sessions."""

import json


def change_call(events, seq, name, args):
    for block in (
        events[seq]["data"]["message"]["content"][0],
        events[seq + 1]["data"],
    ):
        block.update(name=name, arguments=json.dumps(args))
