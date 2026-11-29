import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("audit_corpus.py")
REPOSITORY_ROOT = SCRIPT.parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "data"))
from verify_dream_ai_sft_audits import verify_audit_reports


class CorpusAuditTests(unittest.TestCase):
    def record(self, record_id="one", text="This is a sufficiently long sample record for corpus auditing."):
        return {
            "id": record_id,
            "source": "Human-authored test source",
            "source_group": f"group-{record_id}",
            "source_url": "https://example.org/source",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "rights_basis": "open-license",
            "rights_confirmed": True,
            "privacy_reviewed": True,
            "quality_reviewed": True,
            "approval_granted": True,
            "language": "en",
            "text": text
        }

    def run_audit(self, root, rows, extra=()):
        source = root / "candidate.jsonl"
        output = root / "audit.json"
        source.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8"
        )
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--input", str(source), "--out", str(output), *extra],
            capture_output=True, text=True
        )
        return result, json.loads(output.read_text(encoding="utf-8"))

    def test_repository_smoke_corpora_pass_metadata_triage_without_auto_approval(self):
        repository_root = SCRIPT.parent.parent
        paths = (
            repository_root / "data" / "smoke-test.jsonl",
            repository_root / "data" / "sft-smoke-train.jsonl",
            repository_root / "data" / "sft-smoke-validation.jsonl",
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, source in enumerate(paths):
                output = Path(directory) / f"audit-{index}.json"
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), "--input", str(source),
                     "--out", str(output)],
                    capture_output=True, text=True, timeout=30
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(report["error_count"], 0)
                self.assertEqual(report["possible_pii_findings"], 0)
                self.assertEqual(report["unreviewed_records"], 0)
                self.assertFalse(report["approval_granted"])

    def test_clean_corpus_is_still_not_auto_approved(self):
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [self.record()])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(report["status"], "review_required")
            self.assertFalse(report["approval_granted"])
            self.assertEqual(report["records"], 1)
            self.assertEqual(report["error_count"], 0)

    def test_flags_possible_personal_data_without_copying_it_to_report(self):
        private_text = "Contact learner@example.org or call 0712345678 for help with this lesson."
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [self.record(text=private_text)])
            self.assertEqual(result.returncode, 0, result.stderr)
            codes = {item["code"] for item in report["findings"]}
            self.assertIn("possible_email", codes)
            self.assertIn("possible_kenyan_phone", codes)
            serialized = json.dumps(report)
            self.assertNotIn("learner@example.org", serialized)
            self.assertNotIn("0712345678", serialized)

    def test_flags_international_phone_numbers_without_copying_values(self):
        rows = [
            self.record(
                "us-number",
                "For assistance call +1 (202) 555-0199 during normal business hours."
            ),
            self.record(
                "uk-number",
                "For support call +44 20 7946 0958 during normal business hours."
            ),
            self.record(
                "mixed-numbers",
                "Call 0712345678 locally or +44 20 7946 0958 internationally for help."
            ),
            self.record(
                "kenyan-international",
                "For local assistance in Kenya call +254 712 345 678 during business hours."
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), rows)
            self.assertEqual(result.returncode, 0, result.stderr)
            matches = [
                item for item in report["findings"]
                if item["code"] == "possible_international_phone"
            ]
            self.assertEqual(len(matches), 3)
            serialized = json.dumps(report)
            self.assertNotIn("+1 (202) 555-0199", serialized)
            self.assertNotIn("+44 20 7946 0958", serialized)
            self.assertEqual(
                sum(item["code"] == "possible_kenyan_phone" for item in report["findings"]),
                2
            )

    def test_private_record_identifier_is_not_exposed_in_report(self):
        private_id = "learner@example.org"
        with tempfile.TemporaryDirectory() as directory:
            first = self.record(private_id)
            second = self.record("second", "A different sufficiently long record creates a metadata finding.")
            second["source_group"] = ""
            result, report = self.run_audit(Path(directory), [first, second])
            self.assertEqual(result.returncode, 0, result.stderr)
            serialized = json.dumps(report)
            self.assertNotIn(private_id, serialized)
            self.assertIn('"record_id": "line-2"', serialized)

    def test_duplicate_content_and_incomplete_reviews_are_reported(self):
        first = self.record("first")
        second = self.record("second")
        second["text"] = "  THIS IS A SUFFICIENTLY LONG SAMPLE RECORD FOR CORPUS AUDITING. "
        second["privacy_reviewed"] = False
        second["approval_granted"] = False
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [first, second])
            self.assertEqual(result.returncode, 0, result.stderr)
            codes = {item["code"] for item in report["findings"]}
            self.assertIn("duplicate_normalized_content", codes)
            self.assertIn("human_review_incomplete", codes)
            self.assertEqual(report["unreviewed_records"], 1)


    def test_unicode_compatibility_duplicates_are_reported(self):
        first = self.record("first")
        second = self.record("second")
        second["text"] = first["text"].replace("sample", "ｓａｍｐｌｅ", 1)
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [first, second])
            self.assertEqual(result.returncode, 0, result.stderr)
            duplicates = [
                item for item in report["findings"]
                if item["code"] == "duplicate_normalized_content"
            ]
            self.assertEqual(len(duplicates), 1)
            self.assertEqual(duplicates[0]["duplicate_of_line"], 1)

    def test_invalid_metadata_returns_nonzero_and_writes_report(self):
        row = self.record()
        row["license_url"] = "http://example.org/license"
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [row])
            self.assertEqual(result.returncode, 1)
            self.assertGreater(report["error_count"], 0)
            self.assertFalse(report["approval_granted"])

    def test_rejects_embedded_credentials_in_https_metadata_without_echoing_them(self):
        row = self.record()
        row["source_url"] = "https://reviewer:private@example.org/source"
        row["license_url"] = "https://reviewer:private@example.org/license"
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [row])
            self.assertEqual(result.returncode, 1)
            codes = {item["code"] for item in report["findings"]}
            self.assertIn("invalid_source_url", codes)
            self.assertIn("invalid_license_url", codes)
            self.assertNotIn("reviewer:private", result.stdout)
            self.assertNotIn("reviewer:private", json.dumps(report))

    def test_noncommercial_license_is_reported_without_approving_data(self):
        row = self.record()
        row["license"] = "CC-BY-NC-SA-4.0"
        row["license_url"] = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [row])
            self.assertEqual(result.returncode, 1)
            self.assertGreater(report["error_count"], 0)
            self.assertIn("license_noncommercial_restriction", report["finding_counts"])
            self.assertFalse(report["approval_granted"])

    def test_sharealike_license_is_held_for_review(self):
        row = self.record()
        row["license"] = "CC-BY-SA-4.0"
        row["license_url"] = "https://creativecommons.org/licenses/by-sa/4.0/"
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(Path(directory), [row])
            self.assertEqual(result.returncode, 0)
            self.assertIn("license_share_alike_obligations_require_review", report["finding_counts"])
            self.assertEqual(report["license_policy_status_counts"], {"review_required": 1})
            self.assertFalse(report["approval_granted"])

    def test_duplicate_record_ids_are_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(
                Path(directory), [self.record("same"), self.record("same", "A different sufficiently long sample for this second record.")]
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("duplicate_record_id", {item["code"] for item in report["findings"]})

    def test_oversized_record_is_rejected(self):
        row = self.record(text="x" * 200)
        with tempfile.TemporaryDirectory() as directory:
            result, report = self.run_audit(
                Path(directory), [row], ("--max-record-bytes", "50")
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(report["errors"][0]["code"], "record_too_large")



    def test_real_audit_reports_bind_to_sft_manifest_without_granting_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_dir = root / "train"
            validation_dir = root / "validation"
            train_dir.mkdir()
            validation_dir.mkdir()

            train_result, train_report = self.run_audit(train_dir, [self.record("train")])
            validation_result, validation_report = self.run_audit(
                validation_dir,
                [self.record("validation", "A distinct sufficiently long validation record for the audit integration test.")],
            )
            self.assertEqual(train_result.returncode, 0, train_result.stderr)
            self.assertEqual(validation_result.returncode, 0, validation_result.stderr)
            self.assertFalse(train_report["approval_granted"])
            self.assertFalse(validation_report["approval_granted"])

            train_bytes = (train_dir / "candidate.jsonl").read_bytes()
            validation_bytes = (validation_dir / "candidate.jsonl").read_bytes()
            import hashlib

            manifest = {
                "schema": "dream-sft-splits-v1",
                "dataset_sha256": hashlib.sha256(train_bytes + validation_bytes).hexdigest(),
                "splits": {
                    "train": {
                        "records": 1,
                        "sha256": hashlib.sha256(train_bytes).hexdigest(),
                    },
                    "validation": {
                        "records": 1,
                        "sha256": hashlib.sha256(validation_bytes).hexdigest(),
                    },
                },
            }
            gate = verify_audit_reports(manifest, train_report, validation_report)
            self.assertTrue(gate["passed"])
            self.assertFalse(gate.get("approval_granted", False))

    def test_actual_audit_report_blocks_pending_record_at_sft_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_dir = root / "train"
            validation_dir = root / "validation"
            train_dir.mkdir()
            validation_dir.mkdir()

            pending = self.record("pending")
            pending["approval_granted"] = False
            train_result, train_report = self.run_audit(train_dir, [pending])
            validation_result, validation_report = self.run_audit(
                validation_dir,
                [self.record("validation", "A distinct sufficiently long validation record for the audit integration test.")],
            )
            self.assertEqual(train_result.returncode, 0, train_result.stderr)
            self.assertEqual(validation_result.returncode, 0, validation_result.stderr)
            self.assertEqual(train_report["unreviewed_records"], 1)

            train_bytes = (train_dir / "candidate.jsonl").read_bytes()
            validation_bytes = (validation_dir / "candidate.jsonl").read_bytes()
            import hashlib

            manifest = {
                "schema": "dream-sft-splits-v1",
                "dataset_sha256": hashlib.sha256(train_bytes + validation_bytes).hexdigest(),
                "splits": {
                    "train": {
                        "records": 1,
                        "sha256": hashlib.sha256(train_bytes).hexdigest(),
                    },
                    "validation": {
                        "records": 1,
                        "sha256": hashlib.sha256(validation_bytes).hexdigest(),
                    },
                },
            }
            with self.assertRaisesRegex(ValueError, "unreviewed_records_present"):
                verify_audit_reports(manifest, train_report, validation_report)

if __name__ == "__main__":
    unittest.main()
