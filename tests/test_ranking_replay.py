import json
import io
from pathlib import Path
import unittest
from unittest.mock import patch
from ranking_replay import Event, History, apply_edits, canonical, document_texts, memory_path, transcript_events


class HistoricalReplayTests(unittest.TestCase):
    def test_later_wording_never_answers_earlier_query(self):
        history = History([Event(1, "x.md", "clone 2", "write:a", True),
                           Event(10, "x.md", "clone 3", "edit:b", True)])
        self.assertEqual(history.at(5)[0].content, "clone 2")
        self.assertEqual(history.at(11)[0].content, "clone 3")
        self.assertEqual(history.at(1)[1], "not_observed")

    def test_unrecorded_change_censors_interval(self):
        history = History([Event(1, "x", "a", "git:a"), Event(10, "x", "b", "read:b")])
        self.assertEqual(history.at(5)[1], "unrecorded_change")
        self.assertEqual(history.at(11)[0].content, "b")

    def test_equal_observation_preserves_prior_interval(self):
        history = History([Event(1, "x", "a", "write:a", True), Event(10, "x", "a", "read:b")])
        self.assertEqual(history.at(5)[0].content, "a")

    def test_unknown_mutation_is_not_deletion(self):
        history = History([Event(1, "x", "a", "read:a"), Event(2, "x", None, "unknown:edit", True)])
        self.assertEqual(history.at(1.5)[0].content, "a")
        self.assertEqual(history.at(3)[1], "unknown_mutation")

    def test_deleted_file_is_not_resurrected(self):
        history = History([Event(1, "x", "a", "write:a", True), Event(2, "x", None, "delete:b", True)])
        self.assertEqual(history.at(3)[1], "deleted")

    def test_edit_rejects_ambiguous_or_missing_matches(self):
        for text, old in (("aa", "a"), ("abc", "z")):
            with self.assertRaises(ValueError):
                apply_edits(text, [{"old_string": old, "new_string": "x"}])
        self.assertEqual(apply_edits("aa", [{"old_string": "a", "new_string": "b", "replace_all": True}]), "bb")

    def test_multiedit_is_ordered(self):
        self.assertEqual(apply_edits("a", [{"old_string": "a", "new_string": "b"},
                                           {"old_string": "b", "new_string": "c"}]), "c")

    def test_alias_paths_and_navigation(self):
        self.assertEqual(memory_path(r"C:\Git\docs\memory\index\spikes.md"), "index/spikes.md")
        self.assertEqual(memory_path(r"C:\Users\me\.claude\projects\slug\memory\Fact.md"), "fact.md")
        self.assertEqual(memory_path(r"C:\\Git\\docs\\memory\\Fact.md"), "fact.md")
        self.assertIsNone(memory_path(r"C:\Git\docs\memory\..\secret.md"))

    def test_historical_placement_and_description_match_store(self):
        snapshot = {"x.md": '---\nname: Front title\ndescription: "A fact"\n---\nUnindexed body.',
                    "index/a.md": "- [Old title](../x.md) — Old hook",
                    "memory.md": "- [Other title](x.md) - Other hook"}
        self.assertEqual(document_texts(snapshot)["x.md"], ("Old title. A fact. Old hook", "A fact"))
        snapshot["index/a.md"] = "- [New title](../x.md) — New hook"
        self.assertEqual(document_texts(snapshot)["x.md"][0], "New title. A fact. New hook")

    def test_canonical_line_endings(self):
        self.assertEqual(canonical("\ufeffa\r\nb\rc"), "a\nb\nc")

    def test_only_successful_full_reads_become_snapshots(self):
        records = []
        for identity, file, error in (("full", {"content": "a", "startLine": 1, "numLines": 1, "totalLines": 1}, False),
                                      ("partial", {"content": "b", "startLine": 2, "numLines": 1, "totalLines": 2}, False),
                                      ("failed", {"content": "c", "startLine": 1, "numLines": 1, "totalLines": 1}, True)):
            records += [{"timestamp": "2026-08-01T00:00:01Z", "message": {"content": [
                {"type": "tool_use", "name": "Read", "id": identity, "input": {"file_path": r"C:\Git\docs\memory\x.md"}}]}},
                {"timestamp": "2026-08-01T00:00:02Z", "message": {"content": [
                    {"type": "tool_result", "tool_use_id": identity, "is_error": error}]},
                 "toolUseResult": {"type": "text", "file": file}}]
        path = Path("fake-session.jsonl")
        with patch.object(Path, "rglob", return_value=[path]), patch.object(
                Path, "open", return_value=io.StringIO("\n".join(json.dumps(r) for r in records))):
            events, labels, _, stats = transcript_events(Path("."), [{"file": str(path), "line": 1, "id": "p"}])
        self.assertEqual([(e.content, e.source) for e in events], [("a", "read:full")])
        self.assertEqual(labels["p"], {"x.md"})
        self.assertEqual(stats["partial_reads_not_snapshots"], 1)
        self.assertEqual(stats["failed_or_unstructured_Read"], 1)


if __name__ == "__main__":
    unittest.main()
