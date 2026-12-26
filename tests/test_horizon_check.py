"""Small, isolated fixtures for the standard-library CUDA archive checker."""
import hashlib
import json
import pickle
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import horizon_check as audit


class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "synthetic.pt"

    def store(self, policy, words, tag="cuda:0"):
        meta = dict(policy=policy, seed=1, run="source", log_sha="log", state=tag)
        with ZipFile(self.path, "w") as z:
            z.writestr("synthetic/data.pkl", pickle.dumps(meta))
            z.writestr("synthetic/data/0", bytes(4*words))

    def test_parameter_sizes_include_persistent_buffers(self):
        widths = dict(base=16526, clock=16654, clock_il=16654, horizon_il=16654,
                      full=16654, qr=10816, flow=10832)
        for policy, words in widths.items():
            self.store(policy, words)
            audit.checkpoint(self.path, policy, 1, "source", "log")
        self.store("clock", 16526)
        with self.assertRaisesRegex(ValueError, "size"):
            audit.checkpoint(self.path, "clock", 1, "source", "log")

    def test_wrong_device_or_log(self):
        self.store("qr", 10816, "cpu")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            audit.checkpoint(self.path, "qr", 1, "source", "log")
        with self.assertRaisesRegex(ValueError, "log_sha"):
            audit.checkpoint(self.path, "qr", 1, "source", "wrong")


class Shards(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for key, value in (("STARTS", 2), ("SEEDS", range(2))):
            override = patch.object(audit, key, value)
            override.start()
            self.addCleanup(override.stop)
        self.out = Path(tmp.name)
        (self.out / "eval").mkdir()
        self.maps = ["a", "b"]
        self.episodes = self.out / "test_episodes.csv"
        self.forecasts = self.out / "forecasts.f32"
        header = b"map,seed,policy,start_id,captured\n"
        g4 = ["map,episodes,captures,steps"]
        records, stream = bytearray(header), bytearray()
        for m in self.maps:
            csv, binary = bytearray(), bytearray()
            for seed in range(2):
                for p in audit.COUNTS:
                    for i in range(2):
                        csv.extend(f"{m},{seed},{p},{i},0\n".encode())
                        values = [0.1]*16 if p in ("qr", "flow") else [1.] + [0.]*100
                        binary.extend(struct.pack(f"<{len(values)}f", *values))
            records.extend(csv)
            stream.extend(binary)
            g4.append(f"{m},2,0,200")
            record = dict(device="cuda", frozen="fixture",
                          episodes_sha=hashlib.sha256(header+csv).hexdigest(),
                          forecasts_sha=hashlib.sha256(binary).hexdigest(),
                          g4=dict(map=m, episodes=2, captures=0, steps=200))
            (self.out / "eval" / f"{m}.json").write_text(json.dumps(record))
        self.episodes.write_bytes(records)
        self.forecasts.write_bytes(stream)
        (self.out / "test_g4.csv").write_text("\n".join(g4)+"\n")

    def check(self):
        audit.shards(self.out, self.maps, "fixture")

    def test_reconstructed_hashes(self):
        self.check()
        with self.assertRaisesRegex(ValueError, "frozen"):
            audit.shards(self.out, self.maps, "other")

    def test_binary_corruption_truncation_and_trailing_data(self):
        original = self.forecasts.read_bytes()
        for invalid, pattern in [(original[:-1], "Truncated"), (original+b"X", "Trailing"),
                                 (b"X"+original[1:], "Forecast hash")]:
            self.forecasts.write_bytes(invalid)
            with self.assertRaisesRegex(ValueError, pattern):
                self.check()

    def test_wrong_episode_order_or_bytes(self):
        original = self.episodes.read_bytes()
        self.episodes.write_bytes(original.replace(b"a,0,base,0,0", b"a,0,base,1,0", 1))
        with self.assertRaisesRegex(ValueError, "order"):
            self.check()
        self.episodes.write_bytes(original.replace(b"b,0,qr,0,0", b"b,0,qr,0,1", 1))
        with self.assertRaisesRegex(ValueError, "Episode hash"):
            self.check()


if __name__ == "__main__":
    unittest.main()
