import json
import os
import sqlite3
import subprocess
import sys
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from app.services.prompt_builder import _retrieved_context, format_evidence_for_prompt
from research import audit_drafts
from research.audit_drafts import audit


class DraftAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name, "medqa.db")
        self.connection = sqlite3.connect(self.path)
        self.addCleanup(self.connection.close)
        self.connection.executescript('''
            CREATE TABLE projects (id TEXT PRIMARY KEY);
            CREATE TABLE sources (id TEXT PRIMARY KEY, project_id TEXT, filename TEXT);
            CREATE TABLE chunks (id TEXT PRIMARY KEY, project_id TEXT, source_id TEXT, content TEXT);
            CREATE TABLE qa_pairs (
                id TEXT PRIMARY KEY, project_id TEXT, question TEXT, answer TEXT, metadata TEXT
            );
            INSERT INTO projects VALUES ('project');
            INSERT INTO projects VALUES ('other');
        ''')
        self.chunks = [
            SimpleNamespace(chunk_id="one", source_id="source-one", source_filename="Study Δ",
                            content="A fictional study with uncertain results."),
            SimpleNamespace(chunk_id="two", source_id="source-two", source_filename="Study B",
                            content="Another fictional passage."),
        ]
        for chunk in self.chunks:
            self.connection.execute("INSERT INTO sources VALUES (?, ?, ?)",
                                    (chunk.source_id, "project", chunk.source_filename))
            self.connection.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                                    (chunk.chunk_id, "project", chunk.source_id, chunk.content))
        ordered = self.chunks[::-1]
        self.manifest = _retrieved_context(ordered, format_evidence_for_prompt(ordered))
        self.add_draft("draft", {"retrieved_context": self.manifest})
        self.connection.commit()

    def add_draft(self, pair_id, metadata):
        self.connection.execute("INSERT INTO qa_pairs VALUES (?, ?, ?, ?, ?)",
                                (pair_id, "project", "Fictional question?", "Fictional answer.",
                                 json.dumps(metadata, ensure_ascii=False)))

    def run_audit(self):
        self.connection.commit()
        return audit(self.path, "project")

    def test_current_generator_manifest_and_rotated_unicode_context_match(self):
        before = sha256(self.path.read_bytes()).hexdigest()
        result = self.run_audit()
        self.assertEqual(result["counts"], {"context_matches": 1})
        self.assertEqual(result["rows"][0]["passage_count"], 2)
        self.assertEqual(before, sha256(self.path.read_bytes()).hexdigest())
        self.assertNotIn("Fictional answer", json.dumps(result))

    def test_content_change_and_filename_change_are_detected(self):
        self.connection.execute("UPDATE chunks SET content = 'Changed content' WHERE id = 'one'")
        result = self.run_audit()["rows"][0]
        self.assertEqual(result["status"], "context_mismatch")
        self.assertEqual(result["changed_chunk_ids"], ["one"])
        self.connection.execute("UPDATE chunks SET content = ? WHERE id = 'one'", (self.chunks[0].content,))
        self.connection.execute("UPDATE sources SET filename = 'Renamed' WHERE id = 'source-one'")
        result = self.run_audit()["rows"][0]
        self.assertEqual(result["status"], "context_mismatch")
        self.assertEqual(result["changed_chunk_ids"], [])

    def test_changed_order_is_detected(self):
        manifest = deepcopy(self.manifest)
        manifest["passages"].reverse()
        self.add_draft("order", {"retrieved_context": manifest})
        self.assertEqual(self.run_audit()["counts"], {"context_matches": 1, "context_mismatch": 1})

    def test_cross_project_sources_are_reported_as_missing(self):
        self.connection.execute("UPDATE sources SET project_id = 'other' WHERE id = 'source-one'")
        result = self.run_audit()["rows"][0]
        self.assertEqual(result["status"], "missing_source")
        self.assertEqual(result["missing_chunk_ids"], ["one"])

    def test_legacy_and_malformed_rows_do_not_disappear_from_denominator(self):
        self.add_draft("legacy", {})
        self.add_draft("bad-json", {})
        self.connection.execute("UPDATE qa_pairs SET metadata = '{bad' WHERE id = 'bad-json'")
        for i, manifest in enumerate((None, {}, {**self.manifest, "passages": []},
                                      {**self.manifest, "version": True},
                                      {**self.manifest, "context_sha256": "not-a-hash"})):
            self.add_draft(f"invalid-{i}", {"retrieved_context": manifest})
        result = self.run_audit()
        self.assertEqual(result["total_drafts"], 8)
        self.assertEqual(result["counts"], {
            "context_matches": 1, "missing_manifest": 1, "invalid_metadata": 1, "invalid_manifest": 5,
        })

    def test_cli_exit_codes_and_read_only_access(self):
        root = Path(__file__).resolve().parents[2]
        env = {**os.environ, "PYTHONPATH": str(root / "backend")}

        def invoke(project="project", path=None):
            return subprocess.run(
                [sys.executable, "-m", "research.audit_drafts", "--database", str(path or self.path),
                 "--project-id", project], cwd=root, env=env, capture_output=True, text=True,
            )

        self.assertEqual(invoke().returncode, 0)
        self.add_draft("legacy", {})
        self.connection.commit()
        self.assertEqual(invoke().returncode, 1)
        self.assertEqual(invoke("other").returncode, 1)
        self.assertEqual(invoke("unknown").returncode, 2)
        absent = self.path.with_name("absent.db")
        self.assertEqual(invoke(path=absent).returncode, 2)
        self.assertFalse(absent.exists())

    def test_draft_revision_changes_when_answer_is_edited(self):
        before = self.run_audit()["rows"][0]
        self.connection.execute("UPDATE qa_pairs SET answer = 'Revised answer'")
        after = self.run_audit()["rows"][0]
        self.assertNotEqual(before["draft_sha256"], after["draft_sha256"])
        self.assertEqual(after["status"], "context_matches")

    def review(self, label="supported"):
        row = self.run_audit()["rows"][0]
        return {"qa_pair_id": row["qa_pair_id"], "draft_sha256": row["draft_sha256"],
                "context_sha256": row["context_sha256"], "label": label}

    def test_review_summary_keeps_unreviewed_rows_in_coverage_denominator(self):
        reviews = [self.review()]
        for label in ("contradicted", "insufficient", "conflicting"):
            self.add_draft(label, {"retrieved_context": self.manifest})
            reviews.append({**reviews[0], "qa_pair_id": label, "label": label})
        self.add_draft("unreviewed", {})
        self.connection.commit()
        report = audit(self.path, "project", reviews)["evidence_reviews"]
        self.assertEqual(report["counts"], {
            "supported": 1, "contradicted": 1, "insufficient": 1, "conflicting": 1, "unreviewed": 1,
        })
        self.assertEqual(report["coverage"], 0.8)
        self.assertEqual(report["supported_fraction_among_current_reviews"], 0.25)
        self.assertEqual(report["current_reviews"], 4)

    def test_edited_draft_cannot_reuse_old_review(self):
        review = self.review()
        self.connection.execute("UPDATE qa_pairs SET answer = 'Edited answer'")
        self.connection.commit()
        report = audit(self.path, "project", [review])["evidence_reviews"]
        self.assertEqual(report["counts"], {"stale_review": 1})
        self.assertEqual(report["coverage"], 0)
        self.assertIsNone(report["supported_fraction_among_current_reviews"])

    def test_changed_or_missing_context_does_not_count_as_current_review(self):
        review = self.review()
        self.connection.execute("DELETE FROM sources WHERE id = 'source-one'")
        self.connection.commit()
        report = audit(self.path, "project", [review])["evidence_reviews"]
        self.assertEqual(report["counts"], {"context_unverified": 1})
        self.assertEqual(report["current_reviews"], 0)

    def test_changed_manifest_cannot_reuse_review_even_when_context_matches(self):
        review = self.review()
        self.chunks[0].content = "A replacement passage."
        self.connection.execute("UPDATE chunks SET content = ? WHERE id = 'one'", (self.chunks[0].content,))
        manifest = _retrieved_context(self.chunks[::-1], format_evidence_for_prompt(self.chunks[::-1]))
        self.connection.execute("UPDATE qa_pairs SET metadata = ?", (json.dumps({"retrieved_context": manifest}),))
        self.connection.commit()
        report = audit(self.path, "project", [review])
        self.assertEqual(report["counts"], {"context_matches": 1})
        self.assertEqual(report["evidence_reviews"]["counts"], {"stale_review": 1})

    def test_ambiguous_or_malformed_review_files_fail(self):
        review = self.review()
        cases = [[review, review], [{**review, "qa_pair_id": "other-project-row"}],
                 [{**review, "label": "approved"}], [{**review, "draft_sha256": "bad-hash"}],
                 [{**review, "context_sha256": None}], [None]]
        for reviews in cases:
            with self.subTest(reviews=reviews):
                with self.assertRaises(ValueError):
                    audit(self.path, "project", reviews)
        report = audit(self.path, "project", [])
        self.assertEqual(report["evidence_reviews"]["counts"], {"unreviewed": 1})

    def test_review_cli_status_depends_on_revision_and_label(self):
        root = Path(__file__).resolve().parents[2]
        path = self.path.with_name("reviews.jsonl")
        review = self.review()

        def invoke(records):
            path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "research.audit_drafts", "--database", str(self.path),
                 "--project-id", "project", "--reviews", str(path)], cwd=root,
                env={**os.environ, "PYTHONPATH": str(root / "backend")}, capture_output=True, text=True,
            )

        self.assertEqual(invoke([review]).returncode, 0)
        self.assertEqual(invoke([{**review, "label": "contradicted"}]).returncode, 1)
        self.assertEqual(invoke([]).returncode, 1)
        self.assertEqual(invoke([{**review, "label": "unknown"}]).returncode, 2)
        self.assertEqual(invoke([review, review]).returncode, 2)

    def test_review_cli_rejects_duplicate_keys_without_echoing_review_content(self):
        root = Path(__file__).resolve().parents[2]
        path = self.path.with_name("reviews.jsonl")
        review = json.dumps(self.review())
        command = [sys.executable, "-m", "research.audit_drafts", "--database", str(self.path),
                   "--project-id", "project", "--reviews", str(path)]
        for ambiguous in (
            '{"label":"contradicted",' + review[1:],
            review[:-1] + ', "notes": {"fictional private key": "first", "fictional private key": "second"}}',
        ):
            with self.subTest(record=ambiguous):
                path.write_bytes(("\r\n" + ambiguous + "\r\n").encode("utf-8"))
                process = subprocess.run(command, cwd=root, env={**os.environ, "PYTHONPATH": str(root / "backend")},
                                         capture_output=True, text=True)
                self.assertEqual(process.returncode, 2)
                self.assertIn("Invalid review JSON on line 2: duplicate object key", process.stderr)
                self.assertNotIn("fictional private key", process.stderr)
                self.assertEqual(process.stdout, "")

    def packet_cli(self, path, *options):
        root = Path(__file__).resolve().parents[2]
        return subprocess.run(
            [sys.executable, "-m", "research.audit_drafts", "--database", str(self.path),
             "--project-id", "project", "--review-packet", str(path), *options], cwd=root,
            env={**os.environ, "PYTHONPATH": str(root / "backend")}, capture_output=True, text=True,
        )

    def test_review_packet_preserves_exact_context_order_and_round_trips_labels(self):
        before = sha256(self.path.read_bytes()).hexdigest()
        path = self.path.with_name("review.jsonl")
        process = self.packet_cli(path)
        self.assertEqual(process.returncode, 0, process.stderr)
        row = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(row["question"], "Fictional question?")
        self.assertEqual(row["answer"], "Fictional answer.")
        self.assertEqual(row["project_id"], "project")
        self.assertEqual(row["rendered_context"], format_evidence_for_prompt(self.chunks[::-1]))
        self.assertEqual([passage["chunk_id"] for passage in row["passages"]], ["two", "one"])
        self.assertEqual(row["passages"][1]["source_filename"], "Study Δ")
        self.assertEqual(sha256(row["rendered_context"].encode()).hexdigest(), row["context_sha256"])
        self.assertIsNone(row["label"])
        with self.assertRaises(ValueError):
            audit(self.path, "project", [row])
        report = audit(self.path, "project", [{**row, "label": "supported"}])
        self.assertEqual(report["evidence_reviews"]["counts"], {"supported": 1})
        self.assertEqual(before, sha256(self.path.read_bytes()).hexdigest())
        self.assertNotIn("Fictional", process.stdout)
        self.assertNotIn("Study Δ", process.stdout)
        self.assertEqual(json.loads(process.stdout)["review_packet"],
                         {"written_drafts": 1, "excluded_drafts": 0})
        if os.name == "posix":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_cli_reimports_review_packet_with_unicode_line_separators(self):
        question = "Fictional\u2028question\u2029with\u0085separators?"
        self.connection.execute("UPDATE qa_pairs SET question = ?", (question,))
        self.connection.commit()
        path = self.path.with_name("unicode.jsonl")
        exported = self.packet_cli(path)
        self.assertEqual(exported.returncode, 0, exported.stderr)
        row = json.loads(path.read_bytes())
        self.assertEqual(row["question"], question)
        row["label"] = "supported"
        path.write_bytes(("\r\n" + json.dumps(row, ensure_ascii=False) + "\r\n").encode("utf-8"))

        root = Path(__file__).resolve().parents[2]
        command = [sys.executable, "-m", "research.audit_drafts", "--database", str(self.path),
                   "--project-id", "project", "--reviews", str(path)]
        env = {**os.environ, "PYTHONPATH": str(root / "backend")}
        imported = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
        self.assertEqual(imported.returncode, 0, imported.stderr)
        self.assertEqual(json.loads(imported.stdout)["evidence_reviews"]["current_reviews"], 1)

        with path.open("ab") as file:
            file.write(b'{"label": "fictional confidential text"\r\n')
        broken = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
        self.assertEqual(broken.returncode, 2)
        self.assertIn("Invalid review JSON on line 3", broken.stderr)
        self.assertNotIn("fictional confidential text", broken.stderr)
        self.assertEqual(broken.stdout, "")

    def test_review_packet_excludes_unverified_context_without_losing_denominator(self):
        self.add_draft("legacy", {})
        changed = deepcopy(self.manifest)
        changed["context_sha256"] = "0" * 64
        self.add_draft("changed", {"retrieved_context": changed})
        self.connection.commit()
        path = self.path.with_name("review.jsonl")
        process = self.packet_cli(path)
        self.assertEqual(process.returncode, 1, process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual(report["total_drafts"], 3)
        self.assertEqual(report["review_packet"], {"written_drafts": 1, "excluded_drafts": 2})
        self.assertEqual([json.loads(line)["qa_pair_id"] for line in path.read_text().splitlines()],
                         ["draft"])

    def test_review_rejects_edited_packet_text_with_original_hashes(self):
        path = self.path.with_name("review.jsonl")
        self.assertEqual(self.packet_cli(path).returncode, 0)
        row = {**json.loads(path.read_text(encoding="utf-8")), "label": "supported"}
        edited_passages = deepcopy(row["passages"])
        edited_passages[0]["content"] = "Replacement evidence"
        cases = (
            ({"answer": "Replacement answer"}, "draft text"),
            ({"rendered_context": "Replacement context"}, "rendered context"),
            ({"passages": edited_passages}, "passages do not match"),
            ({"passages": row["passages"][::-1]}, "passages do not match"),
            ({"project_id": "other"}, "different or unspecified project"),
            ({"passages": None}, "requires ordered passages"),
        )
        for changes, error in cases:
            with self.subTest(fields=list(changes)), self.assertRaisesRegex(ValueError, error):
                audit(self.path, "project", [{**row, **changes}])

    def test_review_packet_becomes_stale_when_passage_identity_changes(self):
        path = self.path.with_name("review.jsonl")
        self.assertEqual(self.packet_cli(path).returncode, 0)
        row = {**json.loads(path.read_text(encoding="utf-8")), "label": "supported"}
        original_passage = self.chunks[-1]
        self.connection.execute("INSERT INTO sources VALUES (?, ?, ?)",
                                ("new-source", "project", original_passage.source_filename))
        self.connection.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                                ("new-chunk", "project", "new-source", original_passage.content))
        manifest = deepcopy(self.manifest)
        manifest["passages"][0].update(chunk_id="new-chunk", source_id="new-source")
        self.connection.execute("UPDATE qa_pairs SET metadata = ?",
                                (json.dumps({"retrieved_context": manifest}),))
        self.connection.commit()

        report = audit(self.path, "project", [row])
        self.assertEqual(report["counts"], {"context_matches": 1})
        self.assertEqual(report["rows"][0]["context_sha256"], row["context_sha256"])
        self.assertEqual(report["evidence_reviews"]["counts"], {"stale_review": 1})
        self.assertEqual(report["evidence_reviews"]["current_reviews"], 0)
        self.assertNotIn("Fictional answer.", json.dumps(report))

        minimal = {key: row[key] for key in ("qa_pair_id", "draft_sha256", "context_sha256", "label")}
        self.assertEqual(audit(self.path, "project", [minimal])["evidence_reviews"]["current_reviews"], 1)

    def test_review_packet_validates_source_and_chunk_ids(self):
        path = self.path.with_name("review.jsonl")
        self.assertEqual(self.packet_cli(path).returncode, 0)
        row = {**json.loads(path.read_text(encoding="utf-8")), "label": "supported"}
        for key in ("source_id", "chunk_id"):
            with self.subTest(key=key):
                edited = deepcopy(row)
                edited["passages"][0][key] = "another-id"
                report = audit(self.path, "project", [edited])
                self.assertEqual(report["rows"][0]["review_status"], "stale_review")
                del edited["passages"][0][key]
                with self.assertRaisesRegex(ValueError, "requires passage source and chunk IDs"):
                    audit(self.path, "project", [edited])

    def test_review_packet_sampling_preserves_full_project_denominator(self):
        for n in range(4):
            self.add_draft(f"draft-{n}", {"retrieved_context": self.manifest})
        self.add_draft("legacy", {})
        self.connection.commit()

        def sample(filename, size, seed):
            path = self.path.with_name(filename)
            process = self.packet_cli(path, "--review-sample-size", size, "--review-sample-seed", seed)
            self.assertEqual(process.returncode, 1, process.stderr)
            return json.loads(process.stdout), path.read_bytes()

        report, packet = sample("sample.jsonl", "2", "42")
        self.assertEqual(report["total_drafts"], 6)
        self.assertEqual(report["review_packet"], {
            "written_drafts": 2,
            "excluded_drafts": 1,
            "sampling": {"method": "sha256-rank-v1", "seed": 42, "requested_drafts": 2, "eligible_drafts": 5},
        })
        self.assertEqual((report, packet), sample("repeat.jsonl", "2", "42"))
        full_report, full_packet = sample("all-eligible.jsonl", "10", "42")
        self.assertEqual(full_report["review_packet"]["written_drafts"], 5)
        self.assertEqual(packet.splitlines(), full_packet.splitlines()[:2])
        self.assertEqual(len({json.loads(line)["qa_pair_id"] for line in packet.splitlines()}), 2)
        self.assertNotIn(b'"legacy"', full_packet)
        labelled = [{**json.loads(line), "label": "supported"} for line in packet.splitlines()]
        imported = audit(self.path, "project", labelled)["evidence_reviews"]
        self.assertEqual(imported["coverage"], 2 / 6)

    def test_sample_only_materializes_selected_review_text(self):
        for n in range(8):
            self.add_draft(f"draft-{n}", {"retrieved_context": self.manifest})
        self.add_draft("legacy", {})
        self.connection.commit()

        with patch.object(audit_drafts, "check_context", wraps=audit_drafts.check_context) as check:
            report = audit(self.path, "project", include_review_text=True, review_sample_size=2)
        self.assertEqual(report["counts"], {"context_matches": 9, "missing_manifest": 1})
        self.assertEqual(len(report["review_packet"]), 2)
        self.assertEqual(check.call_count, 12)
        self.assertEqual(sum(call.kwargs["include_review_text"] for call in check.call_args_list), 2)

    def test_review_packet_rejects_invalid_sampling_arguments(self):
        path = self.path.with_name("invalid.jsonl")
        for options in (("--review-sample-size", "0"), ("--review-sample-seed", "2")):
            with self.subTest(options=options):
                process = self.packet_cli(path, *options)
                self.assertEqual(process.returncode, 2)
                self.assertFalse(path.exists())

    def test_review_packet_refuses_overwrite_and_symlink(self):
        path = self.path.with_name("existing.jsonl")
        path.write_text("Existing work", encoding="utf-8")
        process = self.packet_cli(path)
        self.assertEqual(process.returncode, 2)
        self.assertEqual(process.stdout, "")
        self.assertEqual(path.read_text(), "Existing work")
        if os.name == "posix":
            link = path.with_name("link.jsonl")
            link.symlink_to(path)
            self.assertEqual(self.packet_cli(link).returncode, 2)
            self.assertEqual(path.read_text(), "Existing work")

    def test_standard_report_never_includes_review_text(self):
        report = self.run_audit()
        self.assertNotIn("review_packet", report)
        for text in ("Fictional", "Study Δ", self.chunks[0].content, "rendered_context"):
            self.assertNotIn(text, json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
