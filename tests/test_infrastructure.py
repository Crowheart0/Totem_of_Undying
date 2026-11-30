"""Student-visible checks for release layout and training infrastructure."""

import os
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class InfrastructureTest(unittest.TestCase):
    def test_repository_layout_allows_completed_assignment_todos(self):
        release_todos = {
            "mc_rl/agents.py": 1,
            "mc_rl/ppo.py": 2,
            "mc_rl/imitation.py": 1,
            "mc_rl/expert.py": 1,
        }
        for relative, maximum in release_todos.items():
            source = (ROOT / relative).read_text(encoding="utf-8")
            self.assertLessEqual(source.count("TODO(学生)"), maximum, relative)
        self.assertIn(".ta_local/", (ROOT / ".gitignore").read_text(encoding="utf-8"))

        required = (
            "Homework2-Minecraft.md", "CHANGELOG.md",
            "requirements.txt", "submission_template.py",
            "scripts/mcrl.py", "scripts/sweep.py", "tests/test_survival.py",
        )
        for relative in required:
            self.assertTrue((ROOT / relative).is_file(), relative)
        self.assertFalse((ROOT / "student_release").exists())
        self.assertFalse((ROOT / "scripts" / "build_student_package.py").exists())
        ignored = set((ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
        self.assertNotIn("submission.py", ignored)

    def test_gpu_scheduler_resolves_slots_without_cuda(self):
        from scripts.sweep import _command_for_slot, assign_gpu_slots, parse_gpu_slots

        self.assertEqual(parse_gpu_slots("0,0, 2"), ["0", "2"])
        self.assertEqual(parse_gpu_slots("CPU"), ["cpu"])
        self.assertEqual(parse_gpu_slots("auto", device_count=3), ["0", "1", "2"])
        self.assertEqual(parse_gpu_slots("auto", device_count=0), ["cpu"])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2, 4"}):
            self.assertEqual(parse_gpu_slots("auto"), ["2", "4"])
        self.assertEqual(assign_gpu_slots(["a", "b", "c"], ["0", "1"]),
                         [("a", "0"), ("b", "1"), ("c", "0")])
        self.assertEqual(_command_for_slot(["train", "--device", "auto"], "1"),
                         ["train", "--device", "cuda"])
        self.assertEqual(_command_for_slot(["train"], "cpu"), ["train", "--device", "cpu"])

    def test_cli_and_official_scoring_share_completion_rule(self):
        from mc_rl.evaluate import completed_day_from_info

        self.assertTrue(completed_day_from_info({"survival_steps": 23800, "alive": True, "life": 1}))
        self.assertFalse(completed_day_from_info({"survival_steps": 23799, "alive": True, "life": 20}))
        self.assertFalse(completed_day_from_info({"survival_steps": 24000, "alive": False, "life": 0}))

    def test_dashboard_disambiguates_same_named_run_directories(self):
        from mc_rl.render import render_dashboard

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            runs = []
            for size in (64, 96):
                run = root / str(size) / "ppo"
                run.mkdir(parents=True)
                (run / "metrics.jsonl").write_text(json.dumps({
                    "ticks": size,
                    "mean_score": size / 2,
                    "tasks": {"wood": {"score": 50, "success": 1}},
                }) + "\n", encoding="utf-8")
                runs.append(str(run))
            output = root / "nested" / "dashboard.html"
            render_dashboard(runs, str(output))
            page = output.read_text(encoding="utf-8")
        self.assertIn("64/ppo", page)
        self.assertIn("96/ppo", page)


if __name__ == "__main__":
    unittest.main()
