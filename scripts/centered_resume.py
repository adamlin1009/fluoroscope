"""Quarantine a rejected CLI event without replaying the evaluation prompt."""

import argparse
import json
from pathlib import Path

import centered_hosted as client
import crossover_io as io
from centered_inputs import hosted_rows, requests

REJECTION = "Unexpected tool or side effect"


def quarantine(folder):
    panel = hosted_rows(requests(io.read(folder / "inputs/cases.json")))
    allowed = {r["request_id"] for r in panel}
    for line in (folder / "hosted-errors.jsonl").read_text().splitlines():
        key, category = json.loads(line)
        if key not in allowed or category != REJECTION:
            raise ValueError("Only rejected events can be quarantined")
        record = {
            "request_id": key,
            "text": "",
            "status": "rejected_event_no_answer_retained",
            "seconds": None,
            "usage": {},
        }
        path = folder / "hosted" / (key + ".json")
        if not path.exists():
            io.write(path, record)
        if io.read(path) != record:
            raise ValueError("A response exists for the rejected request")


def main(folder, pin):
    if io.sha(folder / "plan.json") != pin:
        raise ValueError("Wrong plan")
    quarantine(folder)
    original = client.decode

    def with_types(stdout):
        try:
            return original(stdout)
        except ValueError:
            # Only record event classes, never tool payloads or reasoning.
            for line in stdout.splitlines():
                event = json.loads(line)
                if event["type"] == "item.completed":
                    if event["item"]["type"] == "error":
                        message = str(event["item"].get("message", "")).lower()
                        kind = next(
                            (
                                k
                                for k in (
                                    "usage limit",
                                    "quota",
                                    "rate limit",
                                    "429",
                                    "login",
                                    "503",
                                    "timeout",
                                    "stream",
                                    "reconnect",
                                    "connection",
                                    "retry",
                                    "websocket",
                                    "fallback",
                                )
                                if k in message
                            ),
                            "unspecified",
                        )
                        print("Rejected event category", kind, flush=True)
                    print(
                        "Rejected response includes item class",
                        event["item"]["type"],
                        flush=True,
                    )
            raise

    client.decode = with_types
    client.main(folder, pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    main(args.folder, args.run)
