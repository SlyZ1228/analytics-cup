"""Byte/HTTP source contracts. All HTTP responses are synthetic and offline."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError, URLError

import polars as pl
from src.data.sources import GitHubMatchSource, LocalMatchSource, MemoryMatch, parse_inventory, SUFFIXES
from src.data.preprocess import process_metadata, process_tracking


class Response(BytesIO):
    def __init__(self, raw):
        super().__init__(raw)
        self.headers = {"Content-Length": str(len(raw))}


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_inventory_validation(self):
        self.assertEqual(parse_inventory(b'[{"id":2},{"id":1}]'), [1, 2])
        for raw in [b'[]', b'{}', b'[{"id":true}]', b'[{"id":1},{"id":1}]', b'[{"id":-1}]', b'broken']:
            with self.assertRaises((ValueError, TypeError)):
                parse_inventory(raw)

    def test_local_remote_read_boundary_parity_no_raw_writes(self):
        (self.root / "1").mkdir()
        inventory = b'[{"id":1}]'
        (self.root / "matches.json").write_bytes(inventory)
        payload = {suffix: b"synthetic:" + suffix.encode() for suffix in SUFFIXES}
        for suffix, raw in payload.items():
            (self.root / "1" / f"1_{suffix}").write_bytes(raw)
        before = set(self.root.rglob("*"))
        calls = []
        def opener(request, timeout):
            calls.append(request.full_url)
            return Response(inventory if request.full_url.endswith("matches.json") else
                            payload[request.full_url.rsplit("/", 1)[1][2:]])
        remote = GitHubMatchSource(opener=opener)
        a, b = LocalMatchSource(self.root).load_match(1), remote.load_match(1)
        self.assertEqual(a.files, b.files)
        self.assertEqual(len(calls), 5)
        self.assertEqual(set(self.root.rglob("*")), before)
        for record in b.provenance:
            self.assertTrue(record["immutable_revision"])
        self.assertEqual(remote.inventory(), [1])
        self.assertEqual(len(calls), 5)  # No repeated inventory fetch.

    def test_invalid_match_before_http(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("Network should not be attempted")
        source = GitHubMatchSource(opener=forbidden)
        for mid in [True, 1.5, "../1", -1]:
            with self.assertRaises(ValueError):
                source.load_match(mid)

    def test_no_silent_inventory_fallback(self):
        source = GitHubMatchSource(opener=lambda *args, **kwargs: Response(b'[{"id":1}]'))
        with self.assertRaisesRegex(ValueError, "inventory"):
            source.load_match(2)

    def test_unsafe_configuration(self):
        for kwargs in [dict(repository="../evil"), dict(revision="../branch"), dict(root="../data"),
                       dict(timeout=0), dict(timeout=float("nan")), dict(timeout=True)]:
            with self.assertRaises(ValueError):
                GitHubMatchSource(**kwargs)

    def test_http_and_network_failures_bounded(self):
        for error, attempts in [(HTTPError("url", 404, "missing", {}, None), 1),
                                (HTTPError("url", 503, "busy", {}, None), 2),
                                (URLError("offline"), 2)]:
            calls = []
            def fail(*args, **kwargs):
                calls.append(1)
                raise error
            with self.assertRaises(RuntimeError):
                GitHubMatchSource(opener=fail).inventory()
            self.assertEqual(len(calls), attempts)

    def test_invalid_content_and_truncation(self):
        for raw in [b"", b"<!DOCTYPE html>error", b"not json"]:
            with self.assertRaises(ValueError):
                GitHubMatchSource(opener=lambda *a, **kw: Response(raw)).inventory()
        def truncated(*args, **kwargs):
            response = Response(b'[{"id":1}]')
            response.headers["Content-Length"] = "100"
            return response
        with self.assertRaisesRegex(ValueError, "Truncated"):
            GitHubMatchSource(opener=truncated).inventory()

    def test_lfs_resolution_and_content_hash(self):
        raw = b'[{"id":1}]'
        pointer = f'version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(raw).hexdigest()}\nsize {len(raw)}\n'.encode()
        calls = []
        def opener(request, **kwargs):
            calls.append(request.full_url)
            return Response(raw if "media.githubusercontent.com" in request.full_url else pointer)
        source = GitHubMatchSource(opener=opener)
        self.assertEqual(source.inventory(), [1])
        self.assertEqual(len(calls), 2)
        self.assertIn("media.githubusercontent.com", source.inventory_provenance["origin"])
        def corrupt(request, **kwargs):
            return Response(b"changed" if "media.githubusercontent.com" in request.full_url else pointer)
        with self.assertRaisesRegex(ValueError, "LFS content"):
            GitHubMatchSource(opener=corrupt).inventory()

    def test_metadata_and_tracking_bytes_exact_local_parity(self):
        import test_preprocessing
        meta, records = test_preprocessing.fixture()
        folder = self.root / "1"
        folder.mkdir()
        files = {"match.json": json.dumps(meta).encode(),
                 "tracking_extrapolated.jsonl": "\n".join(json.dumps(x) for x in records).encode()}
        for suffix, raw in files.items():
            (folder / f"1_{suffix}").write_bytes(raw)
        bundle = MemoryMatch(1, files, [])
        a = process_metadata(1, raw_dir=self.root)
        b = process_metadata(1, source=bundle)
        for x, y in zip(a, b):
            self.assertTrue(x.equals(y))
        x = process_tracking(1, a[1], a[2], a[0], raw_dir=self.root)
        y = process_tracking(1, b[1], b[2], b[0], source=bundle)
        for left, right in zip(x, y):
            self.assertEqual(left.schema, right.schema)
            self.assertTrue(left.equals(right))
        with self.assertRaises(ValueError):
            process_metadata(2, source=bundle)

    def test_event_phase_bytes_same_validation(self):
        import test_event_processing
        from src.data.events import read_source
        from src.data.event_schemas import EVENTS, PHASES
        helper = test_event_processing.EventProcessingTests()
        helper.setUp()
        try:
            for schema, df, suffix in [(EVENTS, helper.e, "dynamic_events.csv"), (PHASES, helper.q, "phases_of_play.csv")]:
                path = self.root / f"1_{suffix}"
                df.write_csv(path)
                a, b = read_source(path, schema, 1), read_source(path.read_bytes(), schema, 1)
                self.assertTrue(a.equals(b))
                with self.assertRaises(ValueError):
                    read_source(path.read_bytes().replace(b"match_id", b"bad_id", 1), schema, 1)
        finally:
            helper.doCleanups()

    def test_memory_bundle_domains(self):
        for mid, files in [(True, {"match.json": b"{}"}), (1, {}),
                           (1, {"../match.json": b"{}"}), (1, {"match.json": "text"}), (1, [])]:
            with self.assertRaises(ValueError):
                MemoryMatch(mid, files, [])


if __name__ == "__main__":
    unittest.main()
