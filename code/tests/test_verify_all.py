"""Exercise source-version checks and the offline verification entry point."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_all


class VerificationTests(unittest.TestCase):
    def test_recorded_sources_and_unexpected_drift(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify_all.verify_sources(ROOT)
        digest = verify_all.digest
        for filename in ("src/sim/game.cpp", "python/pursuit/gnn.py"):
            changed = ROOT / filename
            with (self.subTest(filename=filename),
                  mock.patch.object(verify_all, "digest", lambda path: "0" * 64 if path == changed else digest(path)),
                  self.assertRaisesRegex(ValueError, "Unexpected change")):
                verify_all.verify_sources(ROOT)

    def test_first_failure_stops_before_later_checks(self):
        with (mock.patch.object(sys, "argv", ["verify_all.py", "--stdlib"]),
              mock.patch.object(verify_all, "verify_sources"),
              mock.patch.object(verify_all.subprocess, "run", return_value=mock.Mock(returncode=1)) as run,
              contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()),
              self.assertRaises(SystemExit) as stopped):
            verify_all.main()
        self.assertEqual(stopped.exception.code, 1)
        self.assertEqual(run.call_count, 1)
        self.assertIn("--check", run.call_args.args[0])

    def test_default_checks_are_offline_and_read_only(self):
        with (mock.patch.object(sys, "argv", ["verify_all.py"]),
              mock.patch.object(verify_all, "verify_sources"),
              mock.patch.object(verify_all.subprocess, "run", return_value=mock.Mock(returncode=0)) as run,
              contextlib.redirect_stdout(io.StringIO())):
            verify_all.main()
        self.assertEqual(run.call_count, len(verify_all.OFFLINE) + len(verify_all.ANALYSIS))
        for call in run.call_args_list:
            args = call.args[0]
            self.assertNotIn("scripts/fetch_forecasts.py", args)
            if "scripts/check_study.py" not in args:
                self.assertIn("--check", args)


if __name__ == "__main__":
    unittest.main()
