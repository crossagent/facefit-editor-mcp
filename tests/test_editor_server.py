"""Synthetic MCP editor sandbox tests, no media, no legacy point-review logic."""
import tempfile
import unittest
from pathlib import Path

from facefit_editor.editor_server import Editor, make_server


class TestEditor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ed = Editor(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_paths_and_fresh_output(self):
        with self.assertRaises(ValueError):
            self.ed.path("../outside.json")
        with self.assertRaises(ValueError):
            self.ed.path(str(self.root / "abs.json"))
        self.ed.write_new("out.txt", "hello")
        with self.assertRaises(ValueError):
            self.ed.write_new("out.txt", "overwrite")

    def test_server_constructs_without_legacy_point_tools(self):
        server = make_server(self.root)
        self.assertIsNotNone(server)
        tool_names = {t.name for t in server._tool_manager.list_tools()}
        self.assertTrue({"production_open", "production_status", "production_current", "production_export_html", "production_record_review"} <= tool_names)
        for legacy in ("review_open", "review_set_tier", "review_get_point", "review_set_3d_targets", "facefit_refit"):
            self.assertNotIn(legacy, tool_names)


if __name__ == "__main__":
    unittest.main()
