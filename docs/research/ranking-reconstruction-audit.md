# Historical memory reconstruction: bounded audit

2026-10-23. This checks whether historical memory wording is recoverable. It does not
rerun the embedding models or establish new ranking defaults.

## Practical conclusion

A full historical replay is not necessary to keep curated memories free of decay,
retain RRF, or display each model's own score. The earlier evaluation remains useful
exploratory evidence. It cannot support its stronger claim that every prompt was
tested against the store exactly as it stood then.

The user has since chosen that long-term memories never decay and chats do decay.
The unresolved benchmark issue is therefore not a blocker for that product decision.
Do a full replay only if a future decision depends on a small measured improvement,
or if precise offline quality claims are needed. A small prospective comparison with
judged results is likely more valuable for choosing the gate and chat decay strength.

## Method

The standard-library audit in `tests/ranking_replay.py` reads the earlier tuning
prompt set, Git blobs from the local memory repository, and Claude transcript tool
records. It accepts successful full Read snapshots, successful Write contents, and
Edit/MultiEdit originals and results. It excludes failed and partial reads from
snapshots, excludes reads of memories also maintained in the same prompt from labels,
deduplicates repeated tool results, and never uses an observation for an earlier
prompt. Unreconstructable edits invalidate subsequent content; unexplained changes
between observations censor the preceding interval. Current disk contents validate
the last observation only and are never backdated.

The method assumes content remains unchanged between matching observations. It
cannot detect an unobserved change followed by a revert, recover every shell edit,
or establish the actual modification time from a Git commit. The derived title,
description and placement-hook parser is suitable for this audit; it is not a claim
of embedding parity, particularly when historical index files are unavailable.

## Coverage observed

The final scan at 2026-10-23 11:00 UTC covered 5,135 prompts. After removing reads
of memories maintained in the same prompt, it found 539 read labels on 325 prompts.
Prior note contents were recoverable for 517 of those labels (95.9%). Before the
hook existed, the corresponding counts were 150 of 156 labels on 92 prompts.

It extracted 1,345 full Read snapshots, 370 Edit results and 149 Write results,
and found 184 intervals with unexplained changes. At least one index-metadata gap
affected 3,777 prompt snapshots. This conservative flag can concern an unrelated
theme; it is not a count of failed searches or proof that an entire store is wrong.
Recovering a labelled note therefore does not establish that every candidate's
title, description and index hook are known at that time.

These counts justify retaining a limited audit and qualifying the earlier claims.
They do not establish that correcting history would change the ranking decision.

## Reproduce

```powershell
python tests\ranking_replay.py prepare --prompts <tuning>\prompts.jsonl --transcripts C:\Users\dkushnir\.claude\projects --memory-repo C:\Git\docs --output tests\RankingReplay\artifacts
python -m unittest discover -s tests -p test_ranking_replay.py -v
```

The aggregate output is `reconstruction.json`; per-prompt diagnostics are in
`coverage.jsonl`. Both belong in the ignored `tests/RankingReplay/artifacts/`
directory. The original tuning files and memory store are read-only inputs.

Eleven regression tests cover historical cutoffs, missing changes, unknown mutations,
deletions, edit ambiguity/order, aliases, placement hooks, line endings, and rejection
of failed or partial Read snapshots. This audit changed no production source or floor;
the subsequent chat-decay implementation is a separate change.
