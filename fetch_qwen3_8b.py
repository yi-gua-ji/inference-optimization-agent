"""Download and verify the official Qwen3-8B files from ModelScope."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

REPO = "https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-8B/repo"
FILES = {
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "merges.txt", "vocab.json", "model.safetensors.index.json", "LICENSE",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(folder, record):
    name = record["Path"]
    path = folder / name
    partial = path.with_suffix(path.suffix + ".part")
    size, digest = record["Size"], record["Sha256"].lower()
    if path.is_file():
        if path.stat().st_size != size or sha256(path) != digest:
            raise ValueError(f"Existing file does not match source: {path}")
        print(f"Verified {name}", flush=True)
        return
    url = f"{REPO}?Revision=master&FilePath={quote(name)}"
    for attempt in range(4):
        if not partial.exists() or partial.stat().st_size < size:
            result = subprocess.run(
                ["curl", "-fLsS", "--connect-timeout", "15", "--speed-limit", "32768",
                 "--speed-time", "45", "--continue-at", "-", "--output", str(partial), url]
            )
            if result.returncode:
                continue
        if partial.stat().st_size == size and sha256(partial) == digest:
            partial.rename(path)
            print(f"Verified {name}", flush=True)
            return
        if attempt < 3:
            partial.unlink()
    raise RuntimeError(f"Download or checksum failed: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(parents=True, exist_ok=True)
    manifest = subprocess.check_output(
        ["curl", "-fLsS", "--max-time", "30", f"{REPO}/files?Revision=master&Recursive=true"]
    )
    records = {r["Path"]: r for r in json.loads(manifest)["Data"]["Files"]}
    fetch(folder, records["model.safetensors.index.json"])
    index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf8"))
    shards = set(index["weight_map"].values())
    if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
        raise ValueError("Invalid shard list")
    for name in sorted(FILES - {"model.safetensors.index.json"}):
        fetch(folder, records[name])
    with ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(lambda name: fetch(folder, records[name]), sorted(shards)))
    (folder / "source-files.json").write_bytes(manifest)


if __name__ == "__main__":
    main()
