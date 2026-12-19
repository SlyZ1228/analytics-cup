"""One-match source bytes from local files or the official hosted release.

No network on import, no raw cache, no inferred participation or coordinates.
Only the inventory is retained by a source; a MemoryMatch owns one match's bytes
and must be released before acquiring the next. HTTP unit tests inject an opener.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

OFFICIAL_REPOSITORY = "SkillCorner/opendata"
OFFICIAL_REVISION = "4340d274572876239c154c90bc507a9b3250a656"
SUFFIXES = ("match.json", "tracking_extrapolated.jsonl", "dynamic_events.csv", "phases_of_play.csv")


def match_id(value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("Match ID must be a positive integer")
    return value


def parse_inventory(raw):
    records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError("matches.json must be a nonempty list")
    ids = [match_id(r.get("id") if isinstance(r, dict) else None) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate inventory IDs")
    return sorted(ids)


@dataclass
class MemoryMatch:
    """Raw bytes and actual origin/hash records; never a publication marker."""
    match_id: int
    files: dict[str, bytes]
    provenance: list[dict]

    def __post_init__(self):
        match_id(self.match_id)
        if not isinstance(self.files, dict) or not self.files or any(k not in SUFFIXES or not isinstance(v, bytes) for k, v in self.files.items()):
            raise ValueError("MemoryMatch requires supported file names and unmodified bytes")

    def read(self, suffix):
        if suffix not in SUFFIXES:
            raise ValueError("Unsupported provider file")
        return self.files[suffix]

    def contains(self, suffix):
        return suffix in self.files


class LocalMatchSource:
    """Existing raw root layout: matches.json and <id>/<id>_<suffix>."""

    def __init__(self, root):
        self.root = Path(root)
        self._inventory = None
        self.inventory_provenance = None

    def _read(self, relative):
        path = self.root / relative
        raw = path.read_bytes()
        return raw, {"origin": path.resolve().as_uri(), "bytes": len(raw),
                     "sha256": hashlib.sha256(raw).hexdigest(), "kind": "local"}

    def inventory(self):
        if self._inventory is None:
            raw, self.inventory_provenance = self._read("matches.json")
            self._inventory = parse_inventory(raw)
        return list(self._inventory)

    def _relative(self, mid, suffix):
        return f"{mid}/{mid}_{suffix}"

    def load_match(self, mid):
        mid = match_id(mid)
        if mid not in self.inventory():
            raise ValueError("Match absent from source inventory")
        files, records = {}, [dict(self.inventory_provenance)]
        for suffix in SUFFIXES:
            raw, record = self._read(self._relative(mid, suffix))
            files[suffix] = raw
            records.append({**record, "file": f"{mid}_{suffix}"})
        return MemoryMatch(mid, files, records)


class GitHubMatchSource(LocalMatchSource):
    """Official data/matches layout, finite HTTP timeout, bounded transient retry.

    Defaults pin the verified official commit. A configured branch/tag remains
    explicitly unpinned in provenance; no silent switch to another dataset.
    Data remain in memory. No repository clone, credentials or bulk archive.
    """

    def __init__(self, *, repository=OFFICIAL_REPOSITORY, revision=OFFICIAL_REVISION,
                 root="data", timeout=60., opener=None):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or any(p in {".", ".."} for p in repository.split("/")):
            raise ValueError("Expected owner/repository")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", revision) or revision in {".", ".."}:
            raise ValueError("Unsafe revision")
        parts = root.split("/")
        if not parts or any(not re.fullmatch(r"[A-Za-z0-9_-]+", p) for p in parts):
            raise ValueError("Unsafe source root")
        if isinstance(timeout, bool) or not 0 < float(timeout) < float("inf"):
            raise ValueError("Timeout must be positive and finite")
        self.base_url = f"https://raw.githubusercontent.com/{repository}/{revision}/{root}"
        self.revision = revision
        self.timeout = float(timeout)
        self._opener = opener or urlopen
        self._inventory = None
        self.inventory_provenance = None

    def _relative(self, mid, suffix):
        return f"matches/{mid}/{mid}_{suffix}"

    def _read(self, relative):
        url = self.base_url + "/" + relative
        raw = self._fetch(url)
        pointer_hash = None
        if raw.startswith(b"version https://git-lfs.github.com/spec/"):
            pointer = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?", raw)
            if pointer is None:
                raise ValueError("Malformed Git LFS pointer: " + url)
            pointer_hash = hashlib.sha256(raw).hexdigest()
            url = url.replace("https://raw.githubusercontent.com/", "https://media.githubusercontent.com/media/", 1)
            raw = self._fetch(url)
            if len(raw) != int(pointer[2]) or hashlib.sha256(raw).hexdigest() != pointer[1].decode():
                raise ValueError("Git LFS content size/hash mismatch: " + url)
        return raw, {"origin": url, "revision": self.revision,
            "immutable_revision": bool(re.fullmatch(r"[0-9a-f]{40}", self.revision)),
            "lfs_pointer_sha256": pointer_hash, "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(), "kind": "github"}

    def _fetch(self, url):
        for attempt in range(2):
            try:
                with self._opener(Request(url, headers={"User-Agent": "analytics-cup-reproduction"}), timeout=self.timeout) as response:
                    raw = response.read()
                    content_length = response.headers.get("Content-Length")
                    if content_length is not None and len(raw) != int(content_length):
                        raise ValueError("Truncated HTTP source: " + url)
                if not raw or raw.lstrip().lower().startswith(b"<!doctype html"):
                    raise ValueError("Empty/non-data hosted response: " + url)
                return raw
            except HTTPError as exc:
                if exc.code < 500 or attempt:
                    raise RuntimeError(f"HTTP {exc.code} acquiring {url}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                if attempt:
                    raise RuntimeError(f"Network failure acquiring {url}: {exc}") from exc
        raise RuntimeError("Unreachable HTTP retry state")


def process_match(bundle, output):
    """Use audited transforms and publish one isolated, strict snapshot dataset.

    Output contains generated processed Parquets and a separate single-match
    provenance record. It deliberately does not claim full Pass 2 publication or
    eligibility for the original full-study empirical preflight.
    """
    import time
    import polars as pl
    from src.data.preprocess import process_metadata, process_tracking
    from src.data.pipeline import publish_tables, validate_match_outputs, _write_json_atomic
    from src.data.phases import ingest_phases
    from src.data.events import ingest_events
    from src.data.pressing import build_chains

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Single-match output must be empty; never overwrite a study")
    started = time.perf_counter()
    mid = bundle.match_id
    matches, players, participation = process_metadata(mid, source=bundle)
    frames, tracking = process_tracking(mid, players, participation, matches, source=bundle)
    validate_match_outputs(frames, tracking, mid)
    match = matches.row(0, named=True)
    phases = ingest_phases(bundle.read("phases_of_play.csv"), frames, match)
    events = ingest_events(bundle.read("dynamic_events.csv"), frames, players, phases, match)
    episodes, members, schedule = build_chains(events, frames, phases, players, match)
    processed = output / "processed"
    publish_tables({processed / "matches.parquet": matches, processed / "players.parquet": players,
                    processed / "participation.parquet": participation},
                   marker=processed / "diagnostics/metadata_publication.json")
    publish_tables({processed / "frames" / f"{mid}.parquet": frames,
                    processed / "tracking" / f"{mid}.parquet": tracking},
                   marker=processed / "diagnostics" / f"{mid}_publication.json")
    products = {processed / "events" / f"{mid}.parquet": events,
                processed / "phases" / f"{mid}.parquet": phases}
    for name, df in [("episodes", episodes), ("members", members), ("schedule", schedule)]:
        products[output / "pressing" / name / f"{mid}.parquet"] = df
    publish_tables(products, marker=output / "annotations_publication.json")
    report = {"status": "success", "scope": "single_match_reproduction_not_full_inventory", "match_id": mid,
              "source": bundle.provenance, "seconds": time.perf_counter() - started,
              "rows": {"frames": frames.height, "tracking": tracking.height, "events": events.height,
                       "phases": phases.height, "episodes": episodes.height,
                       "valid_snapshots": frames.filter(pl.col("valid_snapshot")).height},
              "implementation_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in Path(__file__).parent.glob("*.py")},
              "products_sha256": {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in output.rglob("*.parquet")}}
    _write_json_atomic(output / "source_publication.json", report)
    return processed, report


def main():
    import argparse
    from src.data.snapshots import load_snapshot
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", type=int, default=1874553)
    parser.add_argument("--revision", default=OFFICIAL_REVISION)
    parser.add_argument("--local-raw", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/reproduction/one_match"))
    parser.add_argument("--period", type=int, default=2)
    parser.add_argument("--frame", type=int, default=46799)
    args = parser.parse_args()
    source = LocalMatchSource(args.local_raw) if args.local_raw else GitHubMatchSource(revision=args.revision)
    bundle = source.load_match(args.match_id)
    processed, report = process_match(bundle, args.output)
    del bundle
    snapshot = load_snapshot(args.match_id, args.period, args.frame, processed_dir=processed)
    print(json.dumps({"match_id": snapshot.match_id, "period": snapshot.period, "frame": snapshot.frame,
                      "players": len(snapshot.player_ids), "rows": report["rows"], "seconds": report["seconds"]}))


if __name__ == "__main__":
    main()
