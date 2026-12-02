"""Conservative historical-memory coverage audit (Python standard library).

Private per-prompt outputs belong in the ignored artifacts directory.
Only aggregate findings should be copied into docs/research. No source store is modified.
"""
import argparse
import bisect
import json
import math
import os
from pathlib import Path
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

HOOK_START = "2026-09-25T11:41:10.041Z"


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def canonical(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").removeprefix("\ufeff")


def memory_path(value):
    if not isinstance(value, str):
        return None
    path = re.sub(r"/+", "/", value.replace("\\", "/"))
    match = re.search(r"(?i)(?:^|/)(?:git/docs/memory|\.claude/projects/[^/]+/memory)/(.+)$", path)
    if not match:
        return None
    relative = match[1].lower()
    if ".." in relative.split("/") or not relative.endswith(".md"):
        return None
    return relative


def is_note(path):
    return "/" not in path and path != "memory.md"


def json_lines(path):
    with open(path, encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


@dataclass
class Event:
    time: float
    path: str
    content: str | None
    source: str
    mutation: bool = False


class History:
    """A snapshot is usable after it was observed, never before.

    If an observation differs without a recorded mutation, the preceding interval is
    unknown. It is censored rather than filled with either endpoint's wording.
    This cannot detect an unobserved change-and-revert between equal observations.
    """
    def __init__(self, events):
        self.events = sorted(events, key=lambda e: (e.time, e.source))
        self.times = [e.time for e in self.events]
        self.gaps = set()
        for i, event in enumerate(self.events):
            if i and event.content != self.events[i - 1].content and not event.mutation:
                self.gaps.add(i - 1)

    def at(self, time):
        # Strict < excludes observations in the replayed turn at its own timestamp.
        i = bisect.bisect_left(self.times, time) - 1
        if i < 0:
            return None, "not_observed"
        if i in self.gaps:
            return None, "unrecorded_change"
        event = self.events[i]
        if event.source.startswith("unknown:"):
            return None, "unknown_mutation"
        return event, "deleted" if event.content is None else "known"


def apply_edits(original, edits):
    text = canonical(original)
    for edit in edits:
        old = canonical(edit.get("old_string", edit.get("oldString", "")))
        new = canonical(edit.get("new_string", edit.get("newString", "")))
        count = text.count(old) if old else 0
        replace_all = edit.get("replace_all", edit.get("replaceAll", False))
        if not count or (not replace_all and count != 1):
            raise ValueError("edit cannot be applied unambiguously")
        text = text.replace(old, new, -1 if replace_all else 1)
    return text


def git_events(repo):
    def git(*args, data=None):
        return subprocess.run(["git", "-C", str(repo), *args], input=data,
                              capture_output=True, check=True).stdout
    revisions = git("log", "--reverse", "--format=%H %cI", "--", "memory").decode().splitlines()
    events, previous, cache = [], {}, {}
    for revision in revisions:
        commit, date = revision.split()
        tree = {}
        for entry in git("ls-tree", "-rz", commit, "--", "memory").split(b"\0"):
            if not entry:
                continue
            meta, rawpath = entry.split(b"\t", 1)
            path = rawpath.decode()[len("memory/"):].lower()
            if path.endswith(".md") and ("/" not in path or path.startswith("index/")):
                tree[path] = meta.split()[2].decode()
        missing = sorted(set(tree.values()) - cache.keys())
        if missing:
            data = git("cat-file", "--batch", data=("\n".join(missing) + "\n").encode())
            offset = 0
            for blob in missing:
                end = data.index(b"\n", offset)
                size = int(data[offset:end].split()[2])
                cache[blob] = canonical(data[end + 1:end + 1 + size].decode("utf-8-sig"))
                offset = end + size + 2
        for path in sorted(tree.keys() | previous.keys()):
            if tree.get(path) != previous.get(path):
                events.append(Event(timestamp(date), path, cache[tree[path]] if path in tree else None,
                                    "git:" + commit))
        previous = tree
    return events


def transcript_events(root, prompts):
    events, stats = [], Counter()
    labels, maintenance = defaultdict(set), defaultdict(set)
    byfile = defaultdict(list)
    for prompt in prompts:
        byfile[os.path.normcase(os.path.abspath(prompt["file"]))].append(prompt)
    seen = set()
    for path in sorted(root.rglob("*.jsonl")):
        boundaries = sorted(byfile.get(os.path.normcase(os.path.abspath(path)), []), key=lambda p: p["line"])
        line_numbers = [p["line"] for p in boundaries]
        pending = {}
        with path.open(encoding="utf-8", errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                if '"tool_use"' not in line and '"tool_result"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    stats["invalid_json_records"] += 1
                    continue
                blocks = (record.get("message") or {}).get("content", [])
                if not isinstance(blocks, list):
                    continue
                for block in blocks:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_use" and block.get("name") in ("Read", "Write", "Edit", "MultiEdit"):
                        inp = block.get("input") or {}
                        relative = memory_path(inp.get("file_path"))
                        if relative:
                            i = bisect.bisect_right(line_numbers, number) - 1
                            prompt_id = boundaries[i]["id"] if i >= 0 else None
                            pending[block["id"]] = (block["name"], inp, relative, record.get("timestamp"), prompt_id)
                    if block.get("type") != "tool_result":
                        continue
                    call = pending.pop(block.get("tool_use_id"), None)
                    if call is None:
                        continue
                    name, inp, relative, called, prompt_id = call
                    result = record.get("toolUseResult")
                    if block.get("is_error") or not isinstance(result, dict):
                        stats["failed_or_unstructured_" + name] += 1
                        continue
                    ended = record.get("timestamp")
                    if not called or not ended:
                        stats["missing_timestamp"] += 1
                        continue
                    identity = (block.get("tool_use_id"), relative, called)
                    if identity in seen:
                        stats["duplicate_tool_results"] += 1
                        continue
                    seen.add(identity)
                    start, finish = timestamp(called), timestamp(ended)
                    source = name.lower() + ":" + block["tool_use_id"]
                    if name == "Read":
                        file = result.get("file") or {}
                        if result.get("type") != "text" or not isinstance(file.get("content"), str):
                            stats["nontext_read"] += 1
                            continue
                        if prompt_id and is_note(relative):
                            labels[prompt_id].add(relative)
                        if file.get("startLine") == 1 and file.get("numLines", 0) >= file.get("totalLines", math.inf):
                            events.append(Event(finish, relative, canonical(file["content"]), source))
                            stats["full_read_snapshots"] += 1
                        else:
                            stats["partial_reads_not_snapshots"] += 1
                        continue
                    if prompt_id and is_note(relative):
                        maintenance[prompt_id].add(relative)
                    original = result.get("originalFile")
                    if isinstance(original, str):
                        events.append(Event(start, relative, canonical(original), "before:" + source))
                    if name == "Write":
                        content = result.get("content", inp.get("content"))
                    else:
                        edits = inp.get("edits", [inp]) if name == "MultiEdit" else [inp]
                        if original is None:
                            stats["edit_without_original"] += 1
                            # Its result is unknown: invalidate any previously known snapshot.
                            events.append(Event(finish, relative, None, "unknown:" + source, True))
                            continue
                        try:
                            content = apply_edits(original, edits)
                        except ValueError:
                            stats["ambiguous_edit"] += 1
                            events.append(Event(finish, relative, None, "unknown:" + source, True))
                            continue
                    if isinstance(content, str):
                        events.append(Event(finish, relative, canonical(content), source, True))
                        stats["successful_" + name] += 1
    return events, labels, maintenance, stats


LINK = re.compile(r"\[([^\]]*)\]\((?P<prefix>\.\./)?(?P<file>[A-Za-z0-9_.\-]+\.md)\)")


def document_texts(snapshot):
    """Approximate Store.Parse's title, description and hook, without note bodies.

    Duplicate placement links use sorted index order here; production directory order
    is unspecified. This is an audit of text changes, not an embedding parity claim.
    """
    placement = {}
    indexes = sorted(p for p in snapshot if p.startswith("index/") and p.count("/") == 1)
    for path in indexes + (["memory.md"] if "memory.md" in snapshot else []):
        prefix = "../" if path.startswith("index/") else ""
        for line in snapshot[path].splitlines():
            for match in LINK.finditer(line):
                if (match["prefix"] or "") != prefix:
                    continue
                name = match["file"].lower()
                hook = line[match.end():].strip()
                for dash in ("—", "–", "-"):
                    if hook.startswith(dash):
                        hook = hook[len(dash):].lstrip()
                        break
                placement.setdefault(name, (match[1].strip(), hook.strip()))
    out = {}
    for path, content in snapshot.items():
        if not is_note(path):
            continue
        name = description = ""
        lines = content.splitlines()
        if lines and lines[0].strip() == "---":
            for line in lines[1:]:
                if line.strip() == "---":
                    break
                for key in ("name", "description"):
                    if line.startswith(key + ":"):
                        value = line[len(key) + 1:].strip()
                        if len(value) >= 2 and value[0] == value[-1] == '"':
                            value = value[1:-1].strip()
                        if key == "name":
                            name = value
                        else:
                            description = value
        title, hook = placement.get(path, ("", ""))
        title = title or name or Path(path).stem
        text = ". ".join(p.strip() for p in (title, description, hook) if p.strip())
        out[path] = (text, description or title)
    return out


def prepare(args):
    prompts = list(json_lines(args.prompts))
    events = git_events(args.memory_repo)
    transcript, labels, maintenance, stats = transcript_events(args.transcripts, prompts)
    events += transcript
    # Current disk is used only to detect unrecorded changes, never to backdate text.
    now = datetime.now(timezone.utc).timestamp()
    current = {}
    observed = set()
    for path in (args.memory_repo / "memory").rglob("*.md"):
        relative = path.relative_to(args.memory_repo / "memory").as_posix().lower()
        if "/" not in relative or relative.startswith("index/"):
            current[relative] = canonical(path.read_text(encoding="utf-8-sig"))
            events.append(Event(now, relative, current[relative], "disk-validation"))
            observed.add(relative)
    for relative in {e.path for e in events} - observed:
        events.append(Event(now, relative, None, "disk-validation"))
    grouped = defaultdict(list)
    for event in events:
        grouped[event.path].append(event)
    histories = {path: History(rows) for path, rows in grouped.items()}
    current_docs = document_texts(current)
    prompt_rows = []
    statuses = Counter()
    coverage = {"all": Counter(), "before_hook": Counter(), "after_hook": Counter()}
    for prompt in sorted(prompts, key=lambda p: (p["ts"], p["id"])):
        time = timestamp(prompt["ts"])
        snapshot, metadata_gap = {}, False
        states = {}
        for path, history in histories.items():
            event, status = history.at(time)
            statuses[status] += 1
            states[path] = status
            if status == "known":
                snapshot[path] = event.content
            elif status in ("unrecorded_change", "unknown_mutation") and (path.startswith("index/") or path == "memory.md"):
                metadata_gap = True
        docs = document_texts(snapshot)
        relevant = sorted(labels[prompt["id"]] - maintenance[prompt["id"]])
        recovered = set(relevant) & docs.keys()
        pre = time < timestamp(HOOK_START)
        counts = {"labels": len(relevant), "recoverable_labels": len(recovered),
                  "labelled_prompts": bool(relevant), "prompts": 1,
                  "prompts_with_metadata_gap": metadata_gap,
                  "recovered_label_text_differs_from_current": sum(docs[p] != current_docs.get(p) for p in recovered),
                  "known_document_pairs": len(docs),
                  "known_document_text_differs_from_current": sum(text != current_docs.get(p) for p, text in docs.items())}
        for group in ("all", "before_hook" if pre else "after_hook"):
            coverage[group].update(counts)
        prompt_rows.append({"id": prompt["id"], "ts": prompt["ts"], "before_hook": pre,
                            "metadata_gap": metadata_gap,
                            "label_statuses": {p: states.get(p, "not_observed") for p in relevant},
                            "counts": counts})
    write_lines(args.output / "coverage.jsonl", prompt_rows)
    summary = {"extraction": dict(stats), "coverage": {k: dict(v) for k, v in coverage.items()}, "snapshot_statuses": dict(statuses),
               "events": len(events), "files": len(histories), "unknown_intervals": sum(len(h.gaps) for h in histories.values()),
               "sources": {"prompts": str(args.prompts), "transcripts": str(args.transcripts), "memory_repo": str(args.memory_repo)},
               "prepared_utc": datetime.now(timezone.utc).isoformat()}
    (args.output / "reconstruction.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--prompts", type=Path, required=True)
    command.add_argument("--transcripts", type=Path, required=True)
    command.add_argument("--memory-repo", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare(arguments)
