"""Device choice, cache attribution, OOM handling and reader isolation."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from memcompile import CapabilityError, HTTPReader, Memory, models
from memcompile.factory import canonical, index_spec


def fail_oom(*args):
    try:
        raise torch.OutOfMemoryError("CUDA out of memory")
    except Exception as exc:
        raise CapabilityError("Local retrieval failed") from exc


class Devices(unittest.TestCase):
    def test_public_default_matches_development_profile(self):
        reader = HTTPReader("http://127.0.0.1:8023/v1")
        for device, digest in (
            ("cpu", "2cc3912a4764c7c53db562c5bf058010b88e2bb9255717f1b7e788abad93adea"),
            ("cuda", "ad94feb66d59d88d2935125d6b5361427b8712bf6a85d6df40035ba8bbbf5f8f"),
        ):
            with patch.object(models, "resolve_device", return_value=device) as resolve, patch.object(
                models, "retrieval", return_value=Mock()
            ) as retrieve, Memory(":memory:", reader=reader) as m:
                resolve.assert_called_once_with("auto")
                self.assertEqual(retrieve.call_args.args[1:4], (device, m.dtype, 96))
                self.assertEqual(json.loads(m.manifest)["reranker"]["top_n"], 96)
                self.assertEqual(m.config_hash, digest)

    def test_devices(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(models.resolve_device("auto"), "cpu")
            with self.assertRaises(CapabilityError):
                models.resolve_device("cuda")
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "is_bf16_supported", return_value=False
        ):
            self.assertEqual(models.resolve_device("auto"), "cpu")
            with self.assertRaises(CapabilityError):
                models.resolve_device("cuda")
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError):
            self.assertEqual(models.resolve_device("cpu"), "cpu")
        with self.assertRaises(ValueError):
            Memory(":memory:", device="gpu")

    def test_fallback_after_load(self):
        def select(root, device, *args):
            return fail_oom() if device == "cuda" else Mock()

        with patch.object(models, "resolve_device", return_value="cuda"), patch.object(
            models, "retrieval", side_effect=select
        ), patch.object(models, "release_cuda") as release:
            with self.assertWarnsRegex(RuntimeWarning, "CPU float32"), Memory(":memory:") as m:
                self.assertEqual((m.device, m.dtype), ("cpu", "float32"))
            release.assert_called_once()
            with self.assertRaises(CapabilityError):
                Memory(":memory:", device="cuda")

    def test_runtime_oom_restarts_before_reader(self):
        cuda, cpu = Mock(), Mock()
        cuda.search.side_effect = fail_oom
        cpu.search.return_value = (0, [])
        with patch.object(models, "resolve_device", return_value="cuda"), patch.object(
            models, "retrieval", side_effect=[cuda, cpu]
        ), patch.object(models, "release_cuda") as release, Memory(":memory:") as m:
            gpu_hash = m.config_hash
            self.assertEqual(json.loads(m.manifest)["device"], "cuda")
            self.assertEqual(json.loads(m.manifest)["dtype"], "bfloat16")
            with self.assertWarnsRegex(RuntimeWarning, "CPU float32"):
                result = m.ask("Q")
            release.assert_called_once()
            self.assertNotEqual(result.config_hash, gpu_hash)
            self.assertEqual(result.config_hash, sha256(m.manifest.encode()).hexdigest())
            self.assertEqual(json.loads(m.manifest)["index_hash"],
                             canonical(index_spec("cpu", "float32"))[1])
            self.assertEqual(result.usage, ())
            cpu.search.assert_called_once()
            cuda.search.assert_called_once()
            self.assertEqual(m.context("Q", 3328), result.context)

    def test_other_errors_propagate(self):
        cuda = Mock()
        cuda.search.side_effect = CapabilityError("Invalid embeddings")
        with patch.object(models, "resolve_device", return_value="cuda"), patch.object(
            models, "retrieval", return_value=cuda
        ), Memory(":memory:") as m:
            with self.assertRaisesRegex(CapabilityError, "Invalid embeddings"):
                m.context("Q", 3328)
            self.assertEqual(m.device, "cuda")

    def test_digest_recheck(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "file").write_bytes(b"one")
            pins = {"file": sha256(b"one").hexdigest()}
            models.verify(root, pins)
            (root / "file").write_bytes(b"two")
            with self.assertRaisesRegex(CapabilityError, "digest mismatch"):
                models.verify(root, pins)

    def test_n_affects_config_only(self):
        with patch.object(models, "retrieval", return_value=Mock()):
            def spec(n):
                with Memory(":memory:", device="cpu", rerank_top_n=n) as m:
                    return m.config_hash, json.loads(m.manifest)["index_hash"]
            short, long = spec(16), spec(None)
            self.assertNotEqual(short[0], long[0])
            self.assertEqual(short[1], long[1])
            for bad in (-1, 0, True, 1.5, "all"):
                with self.assertRaises(ValueError):
                    spec(bad)


def limited():
    """Run in a separate process. Only this process's allocator is capped."""
    torch.cuda.set_per_process_memory_fraction(.015)
    with Memory(":memory:") as m:
        assert m.device == "cpu" and m.dtype == "float32"
        m.add("Project Linden moved to Bergen.", id="a:t0", thread="a")
        ctx = m.context("Where did Linden move?", 3328)
        assert ctx.ids == ("a:t0",)
        print("Limited allocator", m.device, m.dtype, m.config_hash, ctx.ids,
              "remaining allocated bytes", torch.cuda.memory_allocated())


if __name__ == "__main__":
    if "--limited" in sys.argv:
        limited()
    else:
        unittest.main()
