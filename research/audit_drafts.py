"""Audit stored RAG draft context against a consistent, read-only SQLite snapshot."""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
from pathlib import Path
from types import SimpleNamespace

from app.services.prompt_builder import format_evidence_for_prompt

REVIEW_LABELS = {"supported", "contradicted", "insufficient", "conflicting"}
PACKET_PASSAGE_FIELDS = ("chunk_id", "source_id", "source_filename", "content")


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def draft_digest(question: str, answer: str) -> str:
    revision = json.dumps([question, answer], ensure_ascii=False, separators=(",", ":"))
    return digest(revision)


def valid_manifest(manifest: object) -> bool:
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int:
        return False
    if manifest["version"] != 1 or manifest.get("verification_status") != "retrieval_only":
        return False
    passages = manifest.get("passages")
    if not isinstance(passages, list) or not passages:
        return False
    for passage in passages:
        if not isinstance(passage, dict):
            return False
        if any(not isinstance(passage.get(key), str) or not passage[key]
               for key in ("chunk_id", "source_id", "chunk_sha256")):
            return False
        if not re.fullmatch(r"[0-9a-f]{64}", passage["chunk_sha256"]):
            return False
    value = manifest.get("context_sha256")
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def check_context(connection: sqlite3.Connection, project_id: str, metadata: str | None,
                  *, include_review_text: bool = False) -> dict:
    try:
        data = json.loads(metadata) if metadata is not None else None
    except (TypeError, json.JSONDecodeError):
        return {"status": "invalid_metadata"}
    if data is None:
        return {"status": "missing_manifest"}
    if not isinstance(data, dict):
        return {"status": "invalid_metadata"}
    if "retrieved_context" not in data:
        return {"status": "missing_manifest"}
    manifest = data["retrieved_context"]
    if not valid_manifest(manifest):
        return {"status": "invalid_manifest"}

    chunks, missing, changed = [], [], []
    for passage in manifest["passages"]:
        chunk = connection.execute(
            "SELECT c.content, s.filename FROM chunks c JOIN sources s ON s.id = c.source_id "
            "WHERE c.id = ? AND c.source_id = ? AND c.project_id = ? AND s.project_id = ?",
            (passage["chunk_id"], passage["source_id"], project_id, project_id),
        ).fetchone()
        if chunk is None:
            missing.append(passage["chunk_id"])
            continue
        content, filename = chunk
        if digest(content) != passage["chunk_sha256"]:
            changed.append(passage["chunk_id"])
        chunks.append(SimpleNamespace(source_filename=filename, content=content,
                                      chunk_id=passage["chunk_id"], source_id=passage["source_id"]))
    if missing:
        return {"status": "missing_source", "missing_chunk_ids": missing, "changed_chunk_ids": changed}
    rendered = format_evidence_for_prompt(chunks)
    actual_digest = digest(rendered)
    if changed or actual_digest != manifest["context_sha256"]:
        return {"status": "context_mismatch", "changed_chunk_ids": changed,
                "assembled_context_matches": actual_digest == manifest["context_sha256"]}
    result = {"status": "context_matches", "passage_count": len(chunks),
              "context_sha256": actual_digest}
    if include_review_text:
        result["review_text"] = {
            "rendered_context": rendered,
            "passages": [vars(chunk) for chunk in chunks],
        }
    return result


def validate_packet_text(review: dict, project_id: str, number: int) -> None:
    """Verify the text a reviewer saw against the packet's revision hashes."""
    if review.get("project_id") != project_id:
        raise ValueError(f"Review {number} packet belongs to a different or unspecified project.")
    question, answer, rendered = (review.get(key) for key in ("question", "answer", "rendered_context"))
    if not all(isinstance(value, str) for value in (question, answer, rendered)):
        raise ValueError(f"Review {number} packet requires question, answer and rendered context text.")
    if draft_digest(question, answer) != review["draft_sha256"]:
        raise ValueError(f"Review {number} packet draft text does not match its hash.")
    if digest(rendered) != review["context_sha256"]:
        raise ValueError(f"Review {number} packet rendered context does not match its hash.")
    passages = review.get("passages")
    if not isinstance(passages, list) or not passages:
        raise ValueError(f"Review {number} packet requires ordered passages.")
    chunks = []
    for passage in passages:
        if not isinstance(passage, dict) or not all(
            isinstance(passage.get(key), str) for key in ("source_filename", "content")
        ):
            raise ValueError(f"Review {number} packet requires passage filenames and text.")
        if any(not isinstance(passage.get(key), str) or not passage[key] for key in ("source_id", "chunk_id")):
            raise ValueError(f"Review {number} packet requires passage source and chunk IDs.")
        chunks.append(SimpleNamespace(source_filename=passage["source_filename"], content=passage["content"]))
    if format_evidence_for_prompt(chunks) != rendered:
        raise ValueError(f"Review {number} packet passages do not match the rendered context.")


def index_reviews(reviews: list[dict], project_id: str) -> dict[str, dict]:
    indexed = {}
    for number, review in enumerate(reviews, start=1):
        if not isinstance(review, dict):
            raise ValueError(f"Review {number} must be an object.")
        pair_id = review.get("qa_pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError(f"Review {number} requires a qa_pair_id.")
        if pair_id in indexed:
            raise ValueError(f"Review {number} duplicates a qa_pair_id. Supply one adjudicated label per draft.")
        if not isinstance(review.get("label"), str) or review["label"] not in REVIEW_LABELS:
            raise ValueError(f"Review {number} has an unknown evidence label.")
        for key in ("draft_sha256", "context_sha256"):
            value = review.get(key)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"Review {number} requires a valid {key}.")
        if "rendered_context" in review or "passages" in review:
            validate_packet_text(review, project_id, number)
        indexed[pair_id] = review
    return indexed


def review_status(row: dict, review: dict | None, current_passages: list[dict] | None = None) -> str:
    if review is None:
        return "unreviewed"
    if review["draft_sha256"] != row["draft_sha256"]:
        return "stale_review"
    if row["status"] != "context_matches":
        return "context_unverified"
    if review["context_sha256"] != row["context_sha256"]:
        return "stale_review"
    if "passages" in review:
        reviewed_passages = [
            {key: passage[key] for key in PACKET_PASSAGE_FIELDS} for passage in review["passages"]
        ]
        if reviewed_passages != current_passages:
            return "stale_review"
    return review["label"]


def packet_entry(project_id, row, question, answer, review_text):
    return {
        "project_id": project_id, "qa_pair_id": row["qa_pair_id"],
        "draft_sha256": row["draft_sha256"], "context_sha256": row["context_sha256"],
        "question": question, "answer": answer, **review_text, "label": None,
    }


def sample_review_packet(connection, project_id, rows, size, seed):
    def rank(row):
        return digest(json.dumps([seed, project_id, row["qa_pair_id"]], separators=(",", ":")))

    eligible = (row for row in rows if row["status"] == "context_matches")
    for row in nsmallest(size, eligible, key=rank):
        question, answer, metadata = connection.execute(
            'SELECT question, answer, metadata FROM qa_pairs WHERE project_id = ? AND id = ?',
            (project_id, row["qa_pair_id"]),
        ).fetchone()
        context = check_context(connection, project_id, metadata, include_review_text=True)
        yield packet_entry(project_id, row, question, answer, context["review_text"])


def audit(database: Path, project_id: str, reviews: list[dict] | None = None,
          *, include_review_text: bool = False, review_sample_size: int | None = None,
          review_sample_seed: int = 42) -> dict:
    if review_sample_size is not None and (not include_review_text or review_sample_size < 1):
        raise ValueError("A review sample requires packet export and a positive size.")
    full_packet = include_review_text and review_sample_size is None
    indexed_reviews = index_reviews(reviews, project_id) if reviews is not None else None
    # mode=ro also prevents a typo from silently creating an empty database.
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("BEGIN")
        if connection.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone() is None:
            raise ValueError("Project does not exist in the database.")
        records = connection.execute(
            'SELECT id, question, answer, metadata FROM qa_pairs WHERE project_id = ? ORDER BY id',
            (project_id,),
        )
        rows, packet = [], []
        for pair_id, question, answer, metadata in records:
            review = indexed_reviews.get(pair_id) if indexed_reviews is not None else None
            packet_review = review is not None and "passages" in review
            result = check_context(connection, project_id, metadata,
                                   include_review_text=full_packet or packet_review)
            review_text = result.pop("review_text", None)
            # Bind the report to the text revision without reproducing the text.
            revision = draft_digest(question, answer)
            row = {"qa_pair_id": pair_id, "draft_sha256": revision, **result}
            if indexed_reviews is not None:
                current_passages = review_text["passages"] if review_text is not None else None
                row["review_status"] = review_status(row, review, current_passages)
            rows.append(row)
            if full_packet and review_text is not None:
                packet.append(packet_entry(project_id, row, question, answer, review_text))
        report = {
            "protocol": "medqa-draft-context-audit-v1",
            "scope": "stored_retrieval_context_integrity",
            "project_id": project_id,
            "total_drafts": len(rows),
            "counts": dict(sorted(Counter(row["status"] for row in rows).items())),
            "rows": rows,
        }
        if review_sample_size is not None:
            packet = list(sample_review_packet(connection, project_id, rows, review_sample_size, review_sample_seed))
        if include_review_text:
            report["review_packet"] = packet
        if indexed_reviews is not None:
            unknown = set(indexed_reviews) - {row["qa_pair_id"] for row in rows}
            if unknown:
                raise ValueError(f"{len(unknown)} review IDs do not belong to the audited project.")
            counts = Counter(row["review_status"] for row in rows)
            current = sum(counts[label] for label in REVIEW_LABELS)
            report["evidence_reviews"] = {
                "counts": dict(sorted(counts.items())),
                "current_reviews": current,
                "coverage": current / len(rows) if rows else None,
                "supported_fraction_among_current_reviews": counts["supported"] / current if current else None,
            }
        return report
    finally:
        connection.close()


class DuplicateReviewKey(ValueError):
    """A JSON object in a review record repeats a field."""


def unique_review_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DuplicateReviewKey
    return result


def read_reviews(path: Path) -> list[dict]:
    reviews = []
    # JSONL records end at LF. Unicode separators may appear inside strings.
    with path.open(encoding="utf-8", newline="\n") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                reviews.append(json.loads(line, object_pairs_hook=unique_review_object))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid review JSON on line {number}: {error.msg}") from None
            except DuplicateReviewKey:
                raise ValueError(f"Invalid review JSON on line {number}: duplicate object key") from None
    return reviews


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--reviews", type=Path, help="Optional JSONL of adjudicated evidence-review labels")
    parser.add_argument("--review-packet", type=Path,
                        help="Create a new local JSONL containing draft and verified evidence text for review")
    parser.add_argument("--review-sample-size", type=int,
                        help="Export at most this many verified drafts to the review packet")
    parser.add_argument("--review-sample-seed", type=int,
                        help="Seed for reproducible review sampling (default: 42)")
    args = parser.parse_args()
    if args.review_sample_size is not None and (args.review_packet is None or args.review_sample_size < 1):
        parser.error("--review-sample-size needs a positive size and --review-packet.")
    if args.review_sample_seed is not None and args.review_sample_size is None:
        parser.error("--review-sample-seed needs --review-sample-size.")
    try:
        reviews = read_reviews(args.reviews) if args.reviews is not None else None
        seed = 42 if args.review_sample_seed is None else args.review_sample_seed
        result = audit(args.database, args.project_id, reviews,
                       include_review_text=args.review_packet is not None,
                       review_sample_size=args.review_sample_size, review_sample_seed=seed)
        if args.review_packet is not None:
            packet = result.pop("review_packet")
            eligible = result["counts"].get("context_matches", 0)
            packet_summary = {"excluded_drafts": result["total_drafts"] - eligible}
            if args.review_sample_size is not None:
                packet_summary["sampling"] = {
                    "method": "sha256-rank-v1",
                    "seed": seed,
                    "requested_drafts": args.review_sample_size,
                    "eligible_drafts": eligible,
                }
            # Exclusive creation refuses existing paths (including symlinks). The
            # file contains source text, so restrict access at creation on POSIX.
            descriptor = os.open(args.review_packet, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                for row in packet:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
            result["review_packet"] = {**packet_summary, "written_drafts": len(packet)}
    except (sqlite3.Error, ValueError, OSError) as error:
        parser.exit(2, f"Audit failed: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    matched = result["counts"].get("context_matches", 0)
    if args.reviews is not None:
        matched = result["evidence_reviews"]["counts"].get("supported", 0)
    return int(result["total_drafts"] == 0 or matched != result["total_drafts"])


if __name__ == "__main__":
    raise SystemExit(main())
