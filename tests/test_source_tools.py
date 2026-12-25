import tempfile
import unittest
from pathlib import Path

from ioa.source_tools import git, git_diff, prepare_worktree, read_source, search_source


class SourceToolsTests(unittest.TestCase):
    def test_search_read_and_diff_use_tracked_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            git(repo, "init", "-q")
            file = repo / "scheduler.py"
            file.write_text("# --literal query\ndef schedule():\n    return 1\n", encoding="utf-8")
            git(repo, "add", "scheduler.py")
            git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false", "commit", "-qm", "Fixture")
            self.assertEqual(prepare_worktree(repo, "HEAD", repo, reuse=True)["commit"],
                             git(repo, "rev-parse", "HEAD").strip())
            self.assertEqual(search_source(repo, "--literal query")["matches"][0]["line"], 1)
            self.assertEqual(read_source(repo, "scheduler.py", 2, 1)["lines"][0]["text"],
                             "def schedule():")
            (repo / "private.txt").write_text("private", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                read_source(repo, "private.txt", 1, 1)
            with self.assertRaises(ValueError):
                read_source(repo, "../outside", 1, 1)
            file.write_text("# --literal query\ndef schedule():\n    return 2\n", encoding="utf-8")
            diff = git_diff(repo)
            self.assertIn("+    return 2", diff["diff"])
            self.assertIn("?? private.txt", diff["status"])
