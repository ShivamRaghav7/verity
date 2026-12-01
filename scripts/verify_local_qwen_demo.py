"""Finite local Qwen website smoke check; separate from released benchmarks.

Requires an idle, disposable r0 workspace with no fact or chat history. Records
all actual answers and failures without answer retries or response filtering.
It leaves the original nine fictional facts restored, with chats/history intact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
DIRECT = "Which team owns Kaveri Payment Gateway in release 2?"
THREE_HOP = ("In which Indian city is the office of the on-call contact for the team "
             "that owns Kaveri Payment Gateway in release 2?")


class ReceiptPersistenceError(OSError):
    """Evidence could not be published; this is not a model/HTTP failure."""


def atomic_write(path, value):
    try:
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".local-qwen-", suffix=".json")
    except OSError as exc:
        raise ReceiptPersistenceError(f"Could not create staged receipt in {path.parent}: {exc}") from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # OneDrive/Windows may briefly hold the destination open. Retry only
        # publication of these same bytes, never an HTTP or model request.
        for attempt in range(7):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(.05 * 2 ** attempt)
    except OSError as exc:
        # Keep the staged bytes so a persistent storage problem cannot erase
        # the latest real response. A receipt error must not relabel it wrong.
        raise ReceiptPersistenceError(
            f"Could not publish receipt; staged evidence retained at {temporary}: {exc}") from exc


def public(value):
    if isinstance(value, dict):
        return {key: public(item) for key, item in value.items()
                if key.casefold() not in ("token", "authorization", "x-editguard-token")}
    if isinstance(value, list):
        return [public(item) for item in value]
    return value


def run(base, output, *, normal_conversation=False, timeout=180):
    parsed = urlsplit(base)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost")
            or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
        raise ValueError("Use the local website's loopback HTTP origin")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write("{}\n")  # Exclusive claim; an existing receipt is never replayed.
    cases = [
        ("initial_direct", DIRECT, "Bengaluru Platform Team", 9),
        ("edited_direct", DIRECT, "Pune Reliability Team", 10),
        ("edited_three_hop", THREE_HOP, "Hyderabad", 10),
        ("unaffected_release_1", "Which team owns Kaveri Payment Gateway in release 1?", "Chennai Legacy Team", 10),
        ("unaffected_hosting", "Which Indian city hosts Kaveri Payment Gateway in release 2?", "Bengaluru", 10),
        ("historical_three_hop", THREE_HOP, "Chennai", 9),
        ("current_three_hop", THREE_HOP, "Hyderabad", 10),
        ("rollback_three_hop", THREE_HOP, "Chennai", 11)]
    if normal_conversation:
        cases.append(("normal_conversation", "Explain overfitting in two short sentences.", None, 11))
    receipt = {"schema": "editguard-local-qwen-smoke-v1", "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(), "model": MODEL, "revision": REVISION,
        "assigned_generations": len(cases), "held_out_benchmark_generations": 0,
        "notice": "Local development smoke check on one fictional handbook, not a benchmark or a reproduction of released ReasonKE scores. Actual outputs are retained without answer filtering or retries.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "request_timeout_seconds": timeout, "operations": [], "checks": {}, "persistence_errors": [],
        "cases": [{"id": uid, "question": question, "expected_answer": expected,
                   "expected_revision": revision, "state": "unexecuted"}
                  for uid, question, expected, revision in cases]}
    token = None
    replacement = predecessor = None
    rollback_done = False
    started = time.perf_counter()

    def save(*, deferred=False):
        try:
            atomic_write(output, receipt)
        except ReceiptPersistenceError as exc:
            receipt["persistence_errors"].append({"type": type(exc).__name__, "message": str(exc)})
            if not deferred:
                raise

    def check(name, condition):
        receipt["checks"][name] = bool(condition)
        save()
        if not condition:
            raise ValueError("Smoke check failed: " + name)

    def request(name, path, payload=None, *, expected_status=200):
        row = {"name": name, "path": path, "state": "in_flight"}
        receipt["operations"].append(row)
        save()
        began = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if payload is not None:
            if not token:
                raise ValueError("No website session token")
            headers["X-EditGuard-Token"] = token
        req = Request(base.rstrip("/") + path, headers=headers,
                      data=None if payload is None else json.dumps(payload, allow_nan=False).encode())
        try:
            try:
                response = urlopen(req, timeout=timeout)
            except HTTPError as exc:
                response = exc
            with response:
                raw = response.read(2 * 1024**2 + 1)
                code = response.code
            if len(raw) > 2 * 1024**2:
                raise ValueError("Website response exceeded 2 MiB")
            result = json.loads(raw)
            row.update(http_status=code, response=public(result))
            if code != expected_status:
                raise ValueError(f"{path} returned HTTP {code}; expected {expected_status}")
            row["state"] = "completed"
            return result
        except Exception as exc:
            row.update(state="error", error={"type": type(exc).__name__, "message": str(exc)})
            raise
        finally:
            row["http_seconds"] = time.perf_counter() - began
            # Return an HTTP result to the caller even if publishing this
            # intermediate snapshot fails. The caller records the actual
            # generation before the next strict save/any further request.
            save(deferred=True)

    def record(case, answer, revision, *, historical=False, persist=True):
        case.update(state="returned", response=public(answer), returned_revision=revision)
        evidence = answer.get("evidence", {})
        generation = evidence.get("generation", {})
        valid = (evidence.get("generation_kind") == "model" and generation.get("model") == MODEL
                 and generation.get("revision") == REVISION and not generation.get("fixture")
                 and evidence.get("knowledge_revision") == case["expected_revision"]
                 and revision == case["expected_revision"] and isinstance(answer.get("content"), str)
                 and bool(answer["content"].strip()))
        if historical:
            valid = valid and evidence.get("historical_snapshot") is True and evidence.get("snapshot_revision") == 9
        case["model_and_revision_provenance_valid"] = bool(valid)
        # This diagnostic compares the whole actual final answer; it changes no text.
        target = case["expected_answer"]
        case["strict_alias_match"] = (" ".join(answer.get("content", "").strip().casefold().rstrip(".").split())
                                       == target.casefold()) if target is not None else None
        if persist:
            save()
        print(json.dumps({"id": case["id"], "actual_answer": answer.get("content"),
                          "strict_alias_match": case["strict_alias_match"], "provenance_valid": valid}), flush=True)

    def ask(case):
        try:
            chat = request("create_" + case["id"] + "_chat", "/api/chats", {})["chat"]
            case.update(chat_id=chat["id"], state="in_flight")
            save()
            began = time.perf_counter()
            try:
                result = request("generate_" + case["id"], "/api/chat",
                    {"chat_id": chat["id"], "message": case["question"], "mode": "edited"})
            finally:
                case["http_seconds"] = time.perf_counter() - began
            case["user_message_id"] = result["user"]["id"]
            record(case, result["assistant"], result["revision"])
        except ReceiptPersistenceError:
            raise
        except Exception as exc:
            case.update(state="error", error={"type": type(exc).__name__, "message": str(exc)})
            save()

    def rollback():
        nonlocal rollback_done
        result = request("rollback_owned_replacement", f"/api/corrections/{replacement}/rollback", {})
        check("rollback_revision_11_restores_original_owner", result.get("revision") == 11
              and result.get("correction", {}).get("id") == predecessor
              and result["correction"].get("status") == "active")
        rollback_done = True

    save()
    try:
        status = request("inspect_local_model", "/api/status")
        token = status.get("token")
        model = status.get("model", {})
        receipt["model_status"] = public({key: model[key] for key in (
            "name", "revision", "backend", "ready", "hardware", "precision", "quantization",
            "thinking", "decoding", "max_input_tokens", "max_new_tokens", "load_seconds",
            "weights_changed_by_corrections") if key in model})
        check("ready_exact_local_qwen", model.get("ready") is True and model.get("name") == MODEL
              and model.get("revision") == REVISION and not status.get("busy"))
        memory = request("inspect_r0", "/api/corrections")
        chats = request("inspect_no_chats", "/api/chats")
        check("fresh_disposable_r0_workspace", status.get("revision") == memory.get("revision") == 0
              and not memory.get("corrections") and not memory.get("events") and not chats.get("chats"))
        approved = request("approve_fictional_india_handbook", "/api/examples/india/approve", {})
        initial = request("inspect_approved_r9", "/api/corrections")
        initial_ids = {row["id"] for row in initial["corrections"]}
        check("nine_initial_facts_at_revision_9", approved.get("revision") == initial.get("revision") == 9
              and len(initial_ids) == 9 and all(row["status"] == "active" for row in initial["corrections"]))
        ask(receipt["cases"][0])
        suggestion = approved["suggested_edit"]
        payload = {key: suggestion[key] for key in ("question", "answer", "source", "scope", "identity", "supersedes")}
        predecessor = payload["supersedes"]
        check("replacement_predecessor_belongs_to_demo", predecessor in initial_ids)
        request("reject_canonical_owner_conflict", "/api/corrections",
                {key: value for key, value in payload.items() if key != "supersedes"}, expected_status=409)
        unchanged = request("inspect_rejected_conflict", "/api/corrections")
        check("conflict_preserves_r9", unchanged.get("revision") == 9
              and {row["id"] for row in unchanged["corrections"]} == initial_ids)
        changed = request("approve_explicit_owner_replacement", "/api/corrections", payload)
        replacement = changed["correction"]["id"]
        check("approved_replacement_at_revision_10", changed.get("revision") == 10
              and changed["correction"].get("supersedes") == predecessor)
        for case in receipt["cases"][1:5]:
            ask(case)
        source = receipt["cases"][2]
        compare_cases = receipt["cases"][5:7]
        if source.get("user_message_id"):
            for case in compare_cases:
                case["state"] = "in_flight"
            save()
            began = time.perf_counter()
            try:
                result = request("compare_historical_r9_and_current_r10", "/api/compare",
                    {"chat_id": source["chat_id"], "message_id": source["user_message_id"], "baseline_revision": 9})
                record(compare_cases[0], result["original"], 9, historical=True, persist=False)
                record(compare_cases[1], result["edited"], result["revision"], persist=False)
                save()
            except ReceiptPersistenceError:
                raise
            except Exception as exc:
                for case in compare_cases:
                    if case["state"] == "in_flight":
                        case.update(state="error", error={"type": type(exc).__name__, "message": str(exc)})
            finally:
                receipt["comparison_http_seconds"] = time.perf_counter() - began
                save(deferred=True)
        else:
            for case in compare_cases:
                case["unexecuted_reason"] = "Source three-hop request returned no saved user message. No retry."
        rollback()
        for case in receipt["cases"][7:]:
            ask(case)
        final = request("inspect_restored_initial_facts", "/api/corrections")
        check("original_nine_facts_active_with_history", final.get("revision") == 11
              and len(final["corrections"]) == 10
              and {row["id"] for row in final["corrections"] if row["status"] == "active"} == initial_ids)
        receipt["status"] = "completed"
    except ReceiptPersistenceError as exc:
        receipt.update(status="storage_error", error={"type": type(exc).__name__, "message": str(exc)})
    except Exception as exc:
        receipt.update(status="interrupted", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        if receipt["status"] == "running":
            receipt["status"] = "interrupted"
        if replacement and not rollback_done:
            try:
                rollback()
            except Exception as exc:
                receipt["restoration_error"] = {"type": type(exc).__name__, "message": str(exc)}
        receipt.update(ended_utc=datetime.now(timezone.utc).isoformat(), total_seconds=time.perf_counter() - started,
            initial_handbook_restored=rollback_done,
            state_counts={state: sum(row["state"] == state for row in receipt["cases"])
                          for state in ("returned", "error", "in_flight", "unexecuted")},
            strict_alias_match_count=sum(row.get("strict_alias_match") is True for row in receipt["cases"]),
            strict_alias_denominator=sum(row["expected_answer"] is not None for row in receipt["cases"]),
            all_returned_provenance_valid=all(row.get("model_and_revision_provenance_valid") is True
                                            for row in receipt["cases"] if row["state"] == "returned"))
        save()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8016")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normal-conversation", "--conversation", action="store_true")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 300:
        parser.error("--timeout must be between 1 and 300 seconds")
    result = run(args.base_url, args.output, normal_conversation=args.normal_conversation, timeout=args.timeout)
    print(json.dumps({key: result[key] for key in ("status", "state_counts", "strict_alias_match_count",
        "strict_alias_denominator", "all_returned_provenance_valid", "initial_handbook_restored", "total_seconds")}, indent=2))
    if (result["status"] != "completed" or not result["initial_handbook_restored"]
            or result["state_counts"]["returned"] != result["assigned_generations"]
            or not result["all_returned_provenance_valid"]
            or result["strict_alias_match_count"] != result["strict_alias_denominator"]
            or not all(result["checks"].values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
