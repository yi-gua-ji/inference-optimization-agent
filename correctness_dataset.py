"""Generate the fixed synthetic corpus for the inference regression suite."""
import json
from collections import Counter
from pathlib import Path


def cases():
    rows = []

    def add(category, prompt, **options):
        rows.append(dict(id=f"{category}-{sum(r['category'] == category for r in rows):02}",
                         category=category, prompt=prompt, max_tokens=16) | options)

    for i in range(20):
        add("short", f"Write a four-word title for a story about {['a garden', 'a train', 'the Moon', 'a river'][i % 4]} and box number {i}. Title:")
        notes = " ".join(f"Station {j} logged blue container {1000 + j} at dusk." for j in range(48 + i))
        add("long", f"Read the station log. {notes}\nStation 7: give only its container number. Answer:")
    for i in range(10):
        add("math", f"Give only the integer result of ({i + 13} * 7) - {i * 3}. Answer:")
        add("code", f"Complete this one-line Python function with an expression.\ndef add_offset_{i}(value):\n    return")
        add("dialogue", None, messages=[
            {"role": "user", "content": f"My equipment tag is T-{421 + i}. Remember it."},
            {"role": "assistant", "content": "I have noted your equipment tag."},
            {"role": "user", "content": "Return only the tag I gave you."},
        ])
        prefix = "Inventory record: " + "The lab stores each numbered specimen in a sealed blue box. " * 30
        add("shared_prefix", prefix + f"Specimen {200 + i} was delivered. Return only its number. Answer:")
        detail = " Listed materials include paper, wood, and glass." * (i * 5)
        add("mixed", f"Order number {670 + i}.{detail} Return only the order number. Answer:")
        add("boundary", f"Continue with a list of numbers beginning with {i}. List:",
            max_tokens=1 + i % 2, stop=["\n"] if i % 2 else [])
    return sorted(rows, key=lambda row: row["category"])


if __name__ == "__main__":
    rows = cases()
    assert len(rows) == len({r["id"] for r in rows}) == 100
    path = Path("experiments/correctness/cases.jsonl")
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
    print(dict(Counter(row["category"] for row in rows)))
