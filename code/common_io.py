"""Read experiment records, retaining the latest successful response per ID."""
import json


def load_jsonl(path):
    records = {}
    errors = 0
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            if row.get("error"):
                errors += 1
            else:
                records[row["id"]] = row
    return records, errors
