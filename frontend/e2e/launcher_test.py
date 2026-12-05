"""Launcher behavior checks with subprocesses mocked."""
from pathlib import Path
from unittest.mock import Mock, patch
import unittest

import start_frontend


class LauncherTests(unittest.TestCase):
    def test_existing_build_skips_npm_and_build(self):
        runner = Mock()
        with patch.object(start_frontend, "DIST_INDEX") as index:
            index.is_file.return_value = True
            start_frontend.build_frontend(runner=runner)
        runner.assert_not_called()

    def test_missing_build_installs_only_when_dependencies_are_missing(self):
        runner = Mock()
        with patch.object(start_frontend, "DIST_INDEX") as index, patch.object(start_frontend, "NODE_MODULES") as modules:
            index.is_file.return_value = False
            modules.is_dir.return_value = False
            start_frontend.build_frontend(runner=runner)
        self.assertEqual(runner.call_count, 2)
        self.assertIn("ci", runner.call_args_list[0].args[0])
        self.assertEqual(runner.call_args_list[1].args[0][-2:], ["run", "build"])
        for call in runner.call_args_list:
            self.assertEqual(call.kwargs, {"cwd": start_frontend.FRONTEND_ROOT, "check": True})

    def test_forced_build_reuses_installed_dependencies(self):
        runner = Mock()
        with patch.object(start_frontend, "NODE_MODULES") as modules:
            modules.is_dir.return_value = True
            start_frontend.build_frontend(force=True, runner=runner)
        runner.assert_called_once()
        self.assertEqual(runner.call_args.args[0][-2:], ["run", "build"])

    @patch("start_frontend.subprocess.run")
    @patch("start_frontend.build_frontend")
    def test_main_binds_uvicorn_to_loopback(self, build, run):
        result = start_frontend.main([])
        self.assertEqual(result, 0)
        build.assert_called_once_with(force=False)
        command = run.call_args.args[0]
        self.assertEqual(command[:4], [start_frontend.sys.executable, "-m", "uvicorn", "api:app"])
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--port") + 1], "8000")
        self.assertEqual(run.call_args.kwargs, {"cwd": start_frontend.PROJECT_ROOT, "check": True})


if __name__ == "__main__":
    unittest.main()
