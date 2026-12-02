# Ranking memfind hits: relevance, recency and two-model fusion

Research note, 2026-10-23. Literature and practice only. No code was changed. It is input for the time-travel
benchmark, so that the benchmark tests the right candidates.

## Summary

Most systems that mix recency into retrieval add a decay term to a similarity score: Generative Agents,
LangChain, LlamaIndex, AgentIR, the Grofsky recency prior and TempRALM. A minority multiply: Elasticsearch's
default `boost_mode`, mem0's memory decay, Solr `recip` boosts, LiCoMemory and memfind today. Almost none of
them evaluated the choice. The two that did, on LongMemEval, found two things. Recency helps only on
"what is the latest state" questions. It must stay small, or it buries relevant older items. AgentIR's
additive bonus beats plain RRF by 0.001 R@10, and on one judge it loses, so the gain is within noise. On
fusion, Bruch et al. show that a convex combination of *normalised* scores beats RRF and needs only a few
labelled queries to tune. They also show that RRF's constant matters more than Cormack et al. reported. The
owner's position (1) holds for *raw* cosines. The bge authors say its scores sit in [0.6, 1] and only their
order matters. But the literature does not say scores from two models can never be combined: once each
model is calibrated on its own scale, combining them is standard and often better than RRF. Position (2), a
linear combination, is the common choice, but no published measurement shows it beats a multiplicative
bonus. The benchmark has to settle that. The catch is what "normalised" means. Min-max over the
candidate pool always maps the best candidate to 1, even when nothing is relevant. So relevance must be
normalised against a fixed reference per model, and freshness against an absolute half-life. Cognitive
science adds two points. Forgetting follows a power law, not an exponential or a straight line. And dated
episodes fade while consolidated facts do not. For memfind, that maps to: decay chat chunks, and leave
curated memories undecayed, because they are kept current by being edited. Their file mtime records
maintenance, not when the fact became true. Implicit feedback can tune all this. But the old hook showed
only 3 items, so unshown items have zero exposure. Inverse propensity weighting cannot correct that.
Pooled labels and a small amount of randomisation can.

## Read this first: three separate axes

The benchmark should vary these independently, or it will confound them.

1. **Gate.** Decides whether a hit is shown at all. Today: per-model cosine floors (bge 0.70, gemma 0.38),
   passed if either leg clears its own floor (`ContextHook.Similarity`).
2. **Fusion and normalisation.** How the two models' lists become one ordering. Today: RRF, k = 60.
3. **Freshness.** This splits into three sub-questions:
   - *Combination*: add or multiply.
   - *Shape*: exponential, power, linear or Weibull.
   - *Scope*: which kinds of item it applies to (memories, chats or both).

"Linear" means two different things in this note:
- A **linear combination**, `(1−w)·rel + w·fresh`. This is the owner's proposal.
- A **linear decay shape**, `max(0, 1 − age/maxAge)`, as in Vespa `freshness` or Elasticsearch `linear`.

A linear shape reaches zero at a horizon. The forgetting literature (Q7) favours power or log shapes over
both linear and exponential. You can use a linear combination with any shape.

One ordering rule falls out of every system surveyed: **gate before freshness**. A fresh item must never
rescue a hit that failed the relevance gate. mem0 thresholds before applying decay for the same reason.

## memfind today (facts from the code)

- `ContextHook.Rank`: `rank = base · (1 + boost · 2^(−age_days / halfLife))`, with boost 0 (off) and
  halfLife 7 d. `base` is the RRF score in `both` mode and the cosine for a single model.
- It is applied to memories (timestamp = file last-write time) and chats (message timestamp) alike.
- The gate is per model, on the raw cosine. The printed number is the highest passing cosine across legs,
  with no model label. That puts a bge 0.75 and a gemma 0.45 in the same column. Only the display mixes
  the models, but a reader of the context will compare them.
- 64 candidates per source per leg. Exclusions: the current session id and the current transcript path.
  Duplicate texts are dropped by exact collapsed-text match.
- Both legs score every row by brute force (`ChatIndex.cs` `TensorPrimitives.Dot` over all rows), so the
  full per-query score distribution can be had cheaply. This matters for the z-score gates below.

### Scale arithmetic for RRF, k = 60, two legs

- Maximum fused score is 2/61 ≈ 0.0328, for an item ranked #1 by both models.
- An item ranked #1 by one leg only scores 1/61 ≈ 0.0164.
- An item ranked #20 by both scores 2/80 = 0.025.
- So with k = 60, agreement between the models dominates: a unanimous #20 beats a solo #1.
- Near the top, one rank step in one leg is about 1/61² ≈ 0.00027.
- Today's multiplicative bonus at boost 0.10 adds up to 10% of the item's own RRF, about 0.003 near the
  top. That is enough for a fresh item ranked about #7 by both legs to tie a stale #1
  (1.1 · 2/(60+r) = 2/61 gives r ≈ 7).
- After min-max over a 64-deep pool, one rank step near the top is worth about 0.03. So in
  `(1−w)·rel + w·fresh`, w = 0.1 moves a fully fresh item up about 3 ranks.

Any recency weight must be quoted against these spreads. A bare number like "boost 0.1" means nothing
without them.

## Q1. Recency in agent and LLM memory systems

| System | Formula (quoted) | Normalisation | Defaults | Time key | Half-life equivalent | Evaluated? |
| --- | --- | --- | --- | --- | --- | --- |
| Generative Agents (Park et al. 2023) | score = α_rec·recency + α_imp·importance + α_rel·relevance; recency is "an exponential decay function over the number of sandbox game hours since the memory was last retrieved", decay factor 0.995 | each term "normalized to the range of [0, 1] using min-max scaling" | "all α are set to 1" | last *retrieval* | ≈138 game-hours | No. The ablations remove memory types, not score terms |
| LangChain `TimeWeightedVectorStoreRetriever` | `score = (1.0 - self.decay_rate) ** hours_passed`, then `score += vector_relevance` (plus optional metadata keys) | none; raw relevance score added | `decay_rate=0.01`, `k=4`, `search_kwargs={"k": 100}` | `last_accessed_at`, refreshed for every returned doc | ≈69 h | No |
| LlamaIndex `TimeWeightedPostprocessor` | `time_similarity = (1 - self.time_decay) ** hours_passed`; `similarity = score + time_similarity` | none | `time_decay=0.99`, `top_k=1` | node date metadata | ≈9 minutes (0.01^h) | No |
| LlamaIndex `FixedRecencyPostprocessor` / `EmbeddingRecencyPostprocessor` | sort newest first, keep top_k; or drop near-duplicates of newer nodes when `dot > similarity_cutoff` | n/a | `top_k=1`; `similarity_cutoff=0.7` | `date` metadata | n/a | No |
| mem0 memory decay (platform) | multiplicative "scaling factor in the range 0.3× to 1.5×" on relevance; "threshold filtering happens before decay"; public score clamped to [0, 1] | none stated | ceiling 1.5×, floor 0.3×; shape and half-life not published | last ≤20 *access* timestamps; fallback `event_date` then `updated_at` | not published | No numbers published |
| mem0 write path (Chhikara et al. 2025) | LLM picks ADD / UPDATE / DELETE / NOOP against the top-k similar memories | n/a | n/a | n/a | n/a | Paper evaluates end-to-end only (secondary sources; paper not read) |
| Zep / Graphiti (Rasmussen et al. 2025) | no recency term. Bi-temporal edges: `t_valid`, `t_invalid` (when the fact held) plus `t'created`, `t'expired` (system time). A contradicting edge "invalidates the affected edges by setting their t_invalid to the t_valid of the invalidating edge" | rerankers: RRF, MMR, episode-mentions, node distance, cross-encoder | none | validity interval | n/a | End-to-end on DMR and LongMemEval |
| MemGPT (Packer et al. 2023) | tiers, not a score: main context (system instructions, working context, FIFO queue); recall storage (all messages); archival storage (vector search). Warning at ~70% of the window, flush at 100% with a recursive summary | n/a | n/a | n/a | n/a | End-to-end |
| Letta archival search (docs) | the current page says only "semantically relevant"; no recency or ranking method stated | — | — | — | — | — |
| MemoryBank (Zhong et al. 2024) | "R = e^(−t/S)"; S starts at 1; on recall "We increase S by 1 and reset t to 0" | n/a (used for forgetting, not ranking) | S₀ = 1 | last recall | grows with recalls | No ablation of forgetting |

2024–2026 work that measured something:

- **LiCoMemory** (arXiv 2511.01448) is multiplicative with a Weibull decay:
  `w(Δτ) = exp[−(Δτ/τ̂)^t_k]`, `0 < t_k < 1`, and `R(t) = S_sem × w(Δτ)`.
  - τ̂ is "the median of time gaps across retrieved triples", so the time scale adapts to each query.
  - Default t_k = 0.1.
  - On LongMemEval, "increasing t_k within the range of [0, 0.1] consistently improves the overall
    accuracy". Beyond that, "a sharp drop". Knowledge-update accuracy rises monotonically with t_k. The
    other subsets degrade because decay "overemphasize[s] recent but irrelevant memories".
- **AgentIR** (arXiv 2605.25092) is additive on top of RRF:
  `score = RRF(r_s, r_d) + α·e^(−Δt/τ) + β·w_d`.
  - The bonus is "calibrated so α ≪ max(RRF)", described as "a tie-breaker rather than an override".
  - Design point α = 0.005, τ = 30 d, against max RRF ≈ 0.033. That is the same maximum memfind has: two
    legs at k = 60.
  - The authors say additive "is more robust than the multiplicative variant". No numbers for the
    multiplicative run appear in the paper text, so that claim is unquantified.
  - Sweep over α ∈ {.001, .003, .005, .010, .030} and τ ∈ {7, 14, 30, 60, 120} d. R@10 is flat
    (0.967–0.971) for α ≤ 0.010. α = 0.030 "catastrophically over-weights the bonus" (knowledge-update
    R@10 → 0.74).
  - Multi-session questions gain from τ → ∞, i.e. no decay: +5.26 points.
  - Headline table: plain RRF R@5 0.929 / R@10 0.977 against agent_rrf 0.924 / 0.978. LLM accuracy 0.248
    against 0.254 with the gpt-4o-mini judge, but 0.288 against 0.286 with the gpt-4o judge.
  - So on LongMemEval the recency bonus is within noise overall.
  - The bonus was applied only to question types expected to need recency.
- **Grofsky** (arXiv 2509.19376) uses a convex combination:
  `score = α·cos(q,d) + (1−α)·0.5^(age_days/h)`, α = 0.7, h = 14 d.
  - Cosine is *not* normalised beyond unit vectors.
  - It scores 1.00 on "latest item" tasks that are built to reward recency.
  - In the sensitivity check, α ≤ 0.7 gives 1.00 and α ≥ 0.9 gives 0.667. h was not swept.
  - The revised version calls the method "parameter-sensitive" on real data.
- **TempRALM** (Gade & Jetcheva, arXiv 2401.13222) adds the temporal score:
  `TempRet = s(q,d) + τ(qt,dt)`, with `τ = α_scale/(qt − dt)`.
  - τ is z-scored, then rescaled to the semantic score's mean and standard deviation. This is the one
    system that explicitly normalises the time term onto the relevance scale before adding.
  - Documents dated after the query get −∞.
- **LongMemEval** (Wu et al., arXiv 2410.10813) names five abilities: "information extraction,
  multi-session reasoning, temporal reasoning, knowledge updates, and abstention". It proposes
  "time-aware query expansion" to narrow the search scope by time, rather than a decay prior.
- **"Learning What Not to Forget"** (arXiv 2606.20954) evaluates *eviction* under a context budget, not
  ranking. Recency/FIFO loses there because load-bearing facts are old: an identity fact at turn 5 is
  asked about 400 turns later. It is a warning, not a ranking result.

What the evidence says:

- Additive combination dominates in practice.
- Normalisation, where it exists, is min-max over the candidate set (Generative Agents) or a z-score
  (TempRALM).
- No system evaluated recency in isolation outside LongMemEval.
- Where it was measured, recency helps the latest-state slice and hurts, or does nothing for, the rest.

## Q2. Decay shapes in search engines

**Elasticsearch / OpenSearch `function_score` decay.** Quoted from the Elastic reference. Each shape
scores `decay` at distance `scale` beyond `origin ± offset`.

- gauss: `exp(−max(0, |v − origin| − offset)² / (2σ²))`, with `σ² = −scale² / (2·ln(decay))`
- exp: `exp(λ·max(0, |v − origin| − offset))`, with `λ = ln(decay)/scale`
- linear: `max((s − max(0, |v − origin| − offset)) / s, 0)`, with `s = scale/(1.0 − decay)`. It "sets the
  score to 0 if the field value exceeds twice the user given scale value" at the default decay.
- Defaults: `decay` 0.5 (so `scale` is the half-life point), `offset` 0.
- `score_mode` (combining functions) defaults to `multiply`.
- `boost_mode` (combining the query score with the function) defaults to `multiply`. Also available:
  `replace`, `sum`, `avg`, `max`, `min`.
- The docs give no guidance on choosing a shape.

**Vespa** rank features:

- `freshness(name) = max(1 − age/maxAge, 0)`. The docs say "Scales linearly with age".
- `freshness(name).logscale = (log(maxAge + scale) − log(age + scale)) / (log(maxAge + scale) − log(scale))`,
  with `scale = −halfResponse² / (2·halfResponse − maxAge)`. It returns 0.5 at age = halfResponse.
- Defaults: maxAge = 3·30·24·60·60 s (about 90 days), halfResponse = 7 days.
- Vespa leaves the combination to the user's ranking expression, which is usually a weighted sum.

**Solr.** `recip(x, m, a, b) = a/(m·x + b)`. The current reference uses `recip(rord(creationDate),1,1000,1000)`.
The community idiom `recip(ms(NOW,date),3.16e-11,1,1)` is `1/(1 + age_years)`: hyperbolic, half at one
year, with a heavy tail. It is usually passed in the multiplicative `boost` parameter. That comes from
community and vendor sources; the current reference does not recommend multiply over add.

**When linear?** No primary source gives a rule. Inference:

- Linear (and Vespa's log variant) has a hard horizon. Use it when items past maxAge should get *exactly
  no* bonus, so the relevance order among old items is untouched.
- Exponential and gauss never reach zero. Gauss is flat near the origin, which suits an offset "grace
  period".
- Power and hyperbolic shapes keep a long tail, which matches the forgetting data (Q7).

**Sum vs multiply.** Inference from the formulas:

- Multiplying by `(1 + b·f)` is the same as adding `b·f·base`. So the bonus grows with the base score, and
  its size depends on the raw score scale. That is why multiplicative boosts are tuned per index.
- Adding needs both terms on one scale. That is the normalisation question in Q3.

**Position (2), verdict.**

- No published measurement compares additive and multiplicative recency. AgentIR says additive "is more
  robust" but reports no numbers for the multiplicative run.
- In the one evaluated additive case, the term itself is within noise. AgentIR's R@5 goes 0.929 → 0.924;
  on the gpt-4o judge, accuracy goes 0.288 → 0.286.
- On a gated pool with narrow base scores, the two forms are algebraically close: `b·f·base` against
  `w·f`.
- So support for (2) is adoption and tidiness, not measurement. It is still the better default to test:
  - The weight has a fixed meaning.
  - It does not inflate whichever leg's raw scale is larger.

  C6 exists so the benchmark can settle it.

## Q3. Fusion across retrievers, and gating when scores are not comparable

**RRF** (Cormack, Clarke, Büttcher, SIGIR 2009):

- `RRFscore(d) = Σ_r 1/(k + r(d))`, "where k = 60 was fixed during a pilot investigation and not altered
  during subsequent validation".
- The rationale: "while highly-ranked documents are more important, the importance of lower-ranked
  documents does not vanish", and "the constant k mitigates the impact of high rankings by outlier
  systems".
- Table 1 fuses 30 systems. MAP is 0.2072 at k = 0, 0.2145 at k = 60, 0.2142 at k = 100 and 0.2098 at
  k = 500, so the authors judged k "not critical".
- The same paper gives `CMNZscore(d) = |{r : r(d) ≤ c}| · Σ_{r(d) ≤ c} s_r(d)`. CombMNZ "edges RRF by a
  small margin" on LETOR but has higher variance.
- Important for memfind: those results fuse 30 systems. With two systems, k sets how much agreement
  outweighs a single leg's #1 (see the arithmetic above).

**CombSUM / CombMNZ** (Fox & Shaw, TREC-2, 1994) sum normalised scores, and CombMNZ multiplies by the
number of systems that retrieved the document. Montague & Aslam (CIKM 2001, *Relevance score normalization
for metasearch*) compared standard, sum and z-score normalisation for this. I did not read their paper
here; I am citing it from recollection.

**Bruch, Gai, Ingber** (*An Analysis of Fusion Functions for Hybrid Retrieval*, ACM TOIS 2023,
arXiv 2210.11934):

- Convex combination `f = α·f_sem + (1−α)·f_lex` of normalised scores. Normalisers: min-max (ϕ_mm),
  z-score (ϕ_z) and "theoretical min-max" (ϕ_tmm), which replaces the observed minimum with the score's
  theoretical floor (−1 for cosine).
- All normalisers are computed per query over the union of retrieved candidates.
- Findings:
  - CC outperforms RRF in-domain and out-of-domain.
  - "NDCG swings wildly as a function of rrf parameters". RRF needs a separate η per retriever to
    compete.
  - RRF "disregards the distribution of scores and, as such, discards useful information".
  - The choice of normaliser "is not as consequential as once thought".
  - α converges "with less than 5% of the training data".
- Caveat: two retrievers only (lexical plus dense). Two dense models are not tested.

**Practice:**

- Weaviate moved its default from `rankedFusion` (1/(rank+60)) to `relativeScoreFusion` (per-search
  min-max, then sum) in v1.24. It claims "~6% improvement in recall" on FIQA, an internal benchmark.
- OpenSearch's normalisation processor offers `min_max` (the default), `l2` and `z_score`, with weighted
  arithmetic, geometric or harmonic means. `min_max` takes `lower_bounds` to pin the floor instead of
  using the observed minimum. That is the theoretical-min-max idea in production.
- Qdrant offers DBSF: per-query mean and sample standard deviation per retriever, normalised "using the
  3-sigma extremes as endpoints". Its RRF k defaults to **2**, not 60.

**Before or after fusion?**

- Every surveyed system applies freshness *after* relevance is formed: Generative Agents after min-max,
  AgentIR after RRF, mem0 (multiplicatively) after the threshold.
- No paper compares adding it before fusion. Inference: with RRF, freshness cannot go inside the fusion
  except as a third ranked list. A recency-only list ranks unrelated items, so it is only safe inside an
  already-gated pool.
- With a convex combination, freshness is simply another normalised feature. Before and after are then
  the same thing.

**Gating without comparable scores.** RRF has no absolute meaning, so a gate cannot use it. Options with
sources:

1. **Per-model floors on the raw cosine.** This is the current gate. It is valid because each model is
   compared only with itself. The floors need calibration (Q4).
2. **Per-query standardisation.** z = (cos − μ_q)/σ_q, where μ_q and σ_q come from that model's scores for
   this query. Sources: Bruch ϕ_z, Montague & Aslam, Qdrant DBSF, TempRALM.
   - memfind scans every row, so μ_q and σ_q can cover the *whole* corpus rather than the truncated top-k.
     That avoids the truncation bias Arampatzis et al. model (inference).
3. **Score-distribution cut-offs.** Arampatzis, Kamps & Robertson (SIGIR 2009) choose the rank cut-off
   from the score distribution alone, with truncated normal-exponential models. Manmatha et al. (SIGIR
   2001) model relevant scores as normal and non-relevant as exponential.
4. **Query performance prediction as a "nothing relevant" signal.** Shtok, Kurland & Carmel (ICTIR 2009,
   TOIS 2012): NQC is the standard deviation of the top-k scores; a low spread predicts query drift.
5. **Agreement.** A CombMNZ-style count of the legs that retrieve the item within top-c.

## Q4. Cosine thresholds for embedding models

- **bge.** The bge-small-en-v1.5 model card FAQ says: the similarity distribution is "about in the
  interval [0.6, 1]", so a score above 0.5 does not mean similar. "What matters is the relative order of
  the scores, not the absolute value". Pick a threshold "based on the similarity distribution on your
  data". Its examples are 0.8, 0.85 and 0.9. v1.5 was released "to alleviate the issue of the similarity
  distribution".
- **EmbeddingGemma.** The model card gives prompts (`task: search result | query: `,
  `title: none | text: `) but publishes no score range or threshold.
- **memfind's own probe** (README): bge 0.57 / 0.80 / 0.74 / 0.69 against gemma 0.23 / 0.56 / 0.44 / 0.44
  on the same queries. The scales differ by roughly 0.3.
- **Why scales differ.** Contextual embeddings are anisotropic: they occupy "a narrow cone", so even random
  pairs score high (Ethayarajh, EMNLP 2019). How narrow the cone is depends on the model and its training.
  That explains the different floors.
- **Per-query or global?**
  - A global floor is simple. But a prompt full of boilerplate words lifts *every* cosine, so the same
    floor passes junk for one query and blocks good hits for another.
  - A per-query z-score or percentile adapts to that.
  - A global floor computed from a **null distribution** keeps one number per model with a meaning. Take
    the top-1 cosine of prompts that have no true match; the floor is the p-th percentile, "p% of no-match
    prompts would show nothing" (inference, following the bge FAQ's "your data").
- **No-answer detection.**
  - LongMemEval treats abstention as a core ability.
  - In IR, the tools are QPP (NQC) and score-distribution truncation (Q3).
  - In practice for the hook, "show nothing" is a valid output and should be scored. An empty context is
    better than three irrelevant lines.
- **Position (1), verdict.**
  - *Supported* for raw cosines: no source endorses comparing bge 0.75 to gemma 0.45 directly.
  - *Not supported* as "only ranks can be combined". Bruch et al. and the CombSUM line combine
    per-retriever normalised scores and beat RRF.
  - The fair test is calibrated per-model scores (fixed-reference or z-score) against RRF.

## Q5. Freshness pitfalls

1. **Echo and self-retrieval.**
   - The hook drops the current session and transcript. I checked one transcript: subagent transcripts
     carry the parent's `sessionId` (`…\<session>\subagents\agent-*.jsonl`, `isSidechain: true`), so the
     session's own subagents are excluded too.
   - *Other sessions running the same day* are not excluded. They share the prompt's vocabulary, so they
     score high on relevance, and any recency weight compounds that.
   - Hook output is stored in transcripts as `type: attachment`, `attachment.type:
     hook_additional_context`: 1,215 such headers in 78 transcripts under `C--Git`. `Chats.IsUserOrAssistant`
     skips these.
   - But assistant turns that *quote* injected memories are indexed, so a memory can come back as a chat
     hit.
2. **Duplicates across sources.**
   - Exact-text dedup misses paraphrase: a chat chunk restating a memory note, or a subagent brief
     restating the parent's prompt.
   - MMR (Carbonell & Goldstein 1998; also a Zep reranker) or a cosine-to-already-picked cut handles near
     duplicates.
3. **Timestamps that record edits, not facts.**
   - Memory `ts` is the file's last write. About 101 of ~250 store files (index files included) were last
     written in October 2026.
   - Commits such as "fold pending session memories" (2026-10-08) and the 2026-08-08 consolidation touch
     many files at once. Git first-add dates are floored at 2026-08-08: there are 18 commits under
     `memory/` since then.
   - Git lags the disk badly: `git status` shows 83 uncommitted changes under `memory/`. So "git commit
     time at T" would misdate, or drop, notes that existed at T but were committed later.
   - The notes have no date in their frontmatter.
   - The best fact-time record is a partial one in the transcripts. There are about 241 `Write`/`Edit`
     tool calls on paths containing `\memory\`, across 97 transcripts. Each is timestamped and gives
     creation and edit events. Edits made in Rider or by shell are not in it.
   - Recency on memories, as built today, therefore measures maintenance churn.
4. **Validity is not recency.**
   - Zep and Graphiti invalidate superseded facts with `t_invalid`. mem0 runs UPDATE/DELETE on write.
   - LongMemEval's knowledge-update slice is the only place recency clearly helps. That is the slice
     where a validity model is the principled fix.
   - In memfind, curated notes are corrected in place, so the store is current by construction. The stale
     version survives only in old chats.
   - Inference: a chat chunk older than the last edit of a closely matching memory is more likely
     superseded than useful.
5. **Access-keyed recency creates feedback loops.**
   - LangChain refreshes `last_accessed_at` for every returned document. Generative Agents keys on last
     retrieval. mem0 keys on access history. MemoryBank resets t on recall.
   - In a hook that runs on every prompt, keying on *exposure* is self-reinforcing: shown → fresher →
     shown.
   - Frequency or recency of use must come from deliberate use (a Read or a `memfind show`), never from
     having been injected.
6. **Query type.**
   - Li & Croft (CIKM 2003) apply an exponential date prior only to the class of queries that favour
     recent documents. Efron & Golovchinsky (SIGIR 2011) make the rate query-specific. AgentIR applies its
     bonus only to recency-typed questions.
   - A single global recency weight is a compromise across query types that need opposite behaviour.

## Q6. Tuning offline from implicit feedback, with n in the hundreds

**What counts as a label in memfind.** A Read of a memory file, or `memfind show` of a chat anchor, within
a few turns after the hook showed it, is a positive for that shown item. Inference on the remaining cases:

- Shown and not used is a weak negative. The reader is an LLM that reads all three lines, so whether it
  "examined" an item is close to certain.
- A Read of a memory the hook did *not* show (reached via MEMORY.md and an index file) is a positive that
  does not depend on the hook's exposure. It is the most valuable kind of label.
- Exclude reads of `index/*.md`. Those are driven by MEMORY.md, not by memfind.

About 1,680 `Read` calls on `C:\Git\docs\memory\…` across about 416 transcripts. Another 36 go through the
per-scope junction path `C:\Users\…\.claude\projects\<slug>\memory\…`, so both paths must be mapped to
the same store filename. These are raw grep counts and may include repeats.

**Label bias.** The hook prints a store memory's description in full, and a chat preview of 160
characters. So the agent often uses a hit without ever Reading it.
- Read-based positives over-represent notes whose description was not enough on its own.
- "Shown and not Read" is therefore not a reliable negative.
- The ACT-R frequency signal (C5) inherits the same bias.

**The bias here is selection at a cut-off, not position.**

- Joachims, Swaminathan & Schnabel (WSDM 2017) give the IPS estimator. It is unbiased "if
  Q(o_i(y) = 1 | x_i, ȳ_i, r_i) > 0 for all y that are relevant", with a position-based propensity p_r.
  On small data they need clipping, `max{τ, Q}`; naive training beat IPS on small samples in their
  Figure 1.
- Oosterhuis & de Rijke (SIGIR 2020) show existing counterfactual LTR is "only unbiased if users are
  presented with all relevant items in every ranking". With top-k display you need a stochastic logging
  policy, under which every relevant item has a chance to appear.
- The old bge-only hook showed 3 items, and they came deterministically from bge. Items it never showed
  have propensity 0. No reweighting recovers them.

**Practical routes, cheapest first:**

1. **Pooled explicit labels (TREC-style pooling).** Sample a few hundred historical prompts. Pool the
   top 5 from *every* candidate ranker. Label the pool once, by the owner or an LLM judge with the owner
   spot-checking. Score every candidate on the same pool.
   - This removes exposure bias for any ranker whose top 3 falls inside the pool.
   - Use paired tests: a sign test as in Cormack et al., or a paired bootstrap. AgentIR's differences of
     0.001–0.006 show how small real effects are.
2. **Use the exposure log.** Each `hook_additional_context` attachment records exactly what was shown at
   that prompt. That is the logging policy, recorded per turn.
   - The switch from the bge-only hook to the fused hook is a natural intervention: two rankers logged on
     similar traffic.
   - Agarwal et al. (*Estimating Position Bias without Intrusive Interventions*, WSDM 2019) estimate
     propensities from such "historic feedback logs of multiple different ranking functions". With only
     two rankers and small n, treat the result as indicative.
3. **Randomise a little, going forward.** With ε ≈ 0.1–0.2, fill slot 3 from a wider candidate set. That
   makes the logging policy stochastic, so propensities are nonzero.
   - Then use clipped IPS, or the self-normalised estimator (Swaminathan & Joachims, NeurIPS 2015), which
     avoids propensity overfitting.
4. **Team-draft interleaving.** Radlinski, Kurup & Joachims (CIKM 2008): merge two rankers' lists into the
   three slots and credit each use to the ranker that contributed the item. Their absolute usage metrics
   did not track quality at their sample sizes; interleaving did.
   - Chapelle et al. (TOIS 2012) validate it at scale.
   - Three slots allow few draft picks per prompt. Expect to need a few hundred prompts per comparison
     (inference).

## Q7. Cognitive science of memory: what it says about shape and scope

**ACT-R base-level activation.**

- `B_i = ln(Σ_{j=1..n} t_j^(−d))`: n past uses of item i, t_j the time since the j-th use, d the decay.
- Full activation: `A_i = B_i + Σ_j W_j·S_ji` (context, i.e. relevance) + noise. Retrieval probability:
  `P = 1/(1 + e^(−(A − τ)/s))`.
- Formula as given in arXiv 2505.05083 and the ACT-R tutorial literature. d ≈ 0.5 is the conventional
  default and τ, s are fitted per model (recollection of the ACT-R manual; not fetched).
- Anderson & Schooler (*Reflections of the environment in memory*, Psychological Science 1991) is the basis.
  The probability that an item is needed, in New York Times headlines, parental speech and email, follows
  the same frequency and recency laws as human memory. I read the abstract only; the power-law fits are
  from recollection.
- Two practical points:
  - Recency and frequency are one term. One use long ago and ten uses long ago differ by ln 10.
  - The time term is a power law. One use at age t gives B = −d·ln t, which in odds terms is t^(−d).
- Spacing variants make d depend on the previous activation: `d_k = c·e^(m_{k−1}) + α` (Pavlik & Anderson;
  given in arXiv 1306.0125, which also notes ACT-R sources disagree on d).
- Petrov (ICCM 2006) gives a cheap approximation: keep the most recent uses exact and approximate the rest.
- **Used for ranking:**
  - Reiter-Haas et al. (RecSys 2021): base-level recency plus frequency is "an effective predictor of
    relistening behavior", and co-occurrence (spreading activation) improves R-precision.
  - Kowald, Pujari & Lex (WWW 2017): ACT-R base level for hashtag reuse.
  - arXiv 2505.05083 proposes it for LLM personalisation, with no experiments yet.
  - Practitioner MCP memory servers use d = 0.5 as a scoring overlay. That is not peer-reviewed.

**Shape of forgetting.**

- Wixted & Ebbesen (Psychological Science 1991) compared power, linear, exponential, exponential-power,
  hyperbolic and logarithmic functions on word recall, face recognition and pigeon data, and on
  Ebbinghaus's savings data. The power function fit best each time.
- Rubin & Wenzel (1996) fit 210 data sets with 105 two-parameter functions. Logarithmic, power,
  exponential in √t and hyperbolic in √t were the best and hard to tell apart. Autobiographical memory was
  the main exception.
- Anderson & Tweney (1997) argued that averaging exponential curves across people can produce a power
  curve. Wixted & Ebbesen (1997) found power curves in individual subjects too.
- Murre & Dros (PLoS ONE 2015) replicated Ebbinghaus's curve, with a probable bump at 24 h (sleep).
- **Implication.** Exponential decay, the default in every engineered system above, falls too fast at long
  ages. Linear falls to zero. Power or hyperbolic, `(1 + age/s)^(−d)`, keeps a long tail. Solr's
  `1/(1 + age_years)` is the d = 1 case.

**Episodic vs semantic, and consolidation.**

- Tulving (1972, *Episodic and semantic memory*) separates dated personal events from general knowledge.
  Cited from recollection.
- Complementary learning systems (McClelland, McNaughton & O'Reilly, Psychological Review 1995): the
  hippocampus stores episodes fast; the neocortex extracts structure slowly through replay. Remote memory
  ends up resting on neocortical change.
- Bahrick (1984, *Semantic memory content in permastore*): school Spanish declines for a few years, then
  stays stable for decades. Cited from recollection.
- **Mapping to memfind:**
  - Chat chunks are episodic: dated events whose need fades.
  - Curated notes are semantic: consolidated facts, valid until superseded.
  - The literature supports treating them differently: strong decay for episodes, little or none for
    consolidated facts.
  - For facts, the engineered systems use supersession rather than decay: Zep's `t_invalid`, mem0's
    UPDATE/DELETE, and memfind's practice of editing the note.
  - Generative Agents' "reflection" and Reflexion, as framed by CoALA, are the agent version of
    consolidation: episodic → semantic.
  - The mapping is inference, but every step has a source.

**Working memory vs long-term tiers.**

- CoALA (Sumers et al. 2023, arXiv 2309.02427):
  - Working memory "maintains active and readily available information … for the current decision
    cycle".
  - Episodic memory "stores experience from earlier decision cycles".
  - Semantic memory "stores an agent's knowledge about the world and itself".
  - Procedural memory is code and weights.
  - Retrieval "reads information from long-term memories into working memory".
- MemGPT's main context is working memory, its recall storage is episodic and its archival storage is
  semantic.
- In memfind's setting:
  - The live conversation is working memory. That is why the current session is excluded.
  - Chats are episodic.
  - Notes are semantic.
  - CLAUDE.md and skills are procedural.
- The hook is CoALA's retrieval action, firing on every turn.
- Survey for further reading: Zhang et al., *A Survey on the Memory Mechanism of LLM-based Agents*,
  arXiv 2404.13501 (not read here).

**What memfind has as frequency of use:**

| Signal | Use? |
| --- | --- |
| `Read` tool calls on memory files, in transcripts (~1,680 via `C:\Git\docs\memory`, ~36 via junction paths) | Yes, minus `index/*.md`; biased toward notes whose description was not enough |
| `memfind show <anchor>` calls, for chats | Yes |
| `Write`/`Edit` tool calls on memory files (~241) | Yes: creation and rewrite events, with timestamps |
| Git commits touching a note | Yes, as a rehearsal, but it lags: 83 changes uncommitted |
| Hook exposures (`hook_additional_context`) | **No**, except as the exposure log (Q6) |

## Candidates for the benchmark

Notation:
- `rel′` is a relevance score in [0, 1].
- `f(age)` is a freshness in [0, 1].
- `age` is measured from the replayed prompt's time T, not from today.
- All candidates gate first (C7), then rank.
- Apply freshness to chats only unless the row says otherwise.

| ID | Formula | Grid | Source |
| --- | --- | --- | --- |
| **C0** control | RRF k = 60, no recency. Second control: today's `RRF·(1 + b·2^(−age/h))` with b = 0.1, h = 7 d | RRF k ∈ {10, 30, 60}, or per-leg k | Cormack 2009; Bruch (k sensitivity) |
| **C1** additive on RRF | `RRF + α·e^(−age/τ)` | α ∈ {0.0005, 0.001, 0.002, 0.003, 0.005} (≈ 1.5–15% of max RRF 0.033); τ ∈ {7, 14, 30, 60, 120, ∞} d | AgentIR |
| **C2** owner's convex combination | `(1−w)·rel′ + w·2^(−age/h)`. rel′ is one of: (a) min-max of RRF over the gated pool; (b) mean of per-model fixed-reference cosines `clip((cos − lo_m)/(hi_m − lo_m), 0, 1)` with lo_m = the model's null-p95 and hi_m = its p99.9 of top-1 (CombSUM over calibrated scores); (c) mean over models of Φ(z_q), with z_q against the full-corpus distribution for that query | w ∈ {0, .05, .1, .2, .3}; h ∈ {1, 3, 7, 14, 30, 90} d; rel′ ∈ {a, b, c} | Generative Agents; Grofsky; Bruch (CC with ϕ_mm / ϕ_tmm / ϕ_z); TempRALM (z) |
| **C3** per kind | C2 with separate weights: w_mem for memories and w_chat for chats | w_mem ∈ {0, .02, .05}; w_chat from the C2 grid | Q7 episodic/semantic; Zep (supersession); Q5 pitfall 3 |
| **C4** shape | C2 or C3 with f = power `(1 + age/s)^(−d)`, or f = linear `max(0, 1 − age/maxAge)` | power: d ∈ {0.3, 0.5, 1.0}, s ∈ {0.5, 1, 7} d; linear: maxAge ∈ {30, 90, 180} d | Wixted & Ebbesen; Rubin & Wenzel; Solr `recip`; Vespa `freshness`; ES `linear` |
| **C5** ACT-R base level for memories | `f = σ((B − τ_B)/s)` with `B = ln Σ_j (t_j + t₀)^(−d)` over uses (Write/Edit calls, git commits, Read calls under either path; never exposures); combined as in C3 | d ∈ {0.3, 0.5, 0.7}; t₀ = 1 h; τ_B = store median of B; s ∈ {0.5, 1}; w_mem ∈ {0, .05, .1, .2} | Anderson & Schooler; ACT-R; Reiter-Haas 2021 |
| **C6** multiplicative challenger | `RRF · exp(−(age/τ̂)^k)`, τ̂ = median age in the gated pool | k ∈ {0.05, 0.1, 0.2} | LiCoMemory |
| **C7** gate (run under C0 and under the best ranker) | (i) recalibrated per-model floors; (ii) null-distribution percentile per model; (iii) per-query full-corpus z ≥ z₀ on any leg; (iv) relative: cos ≥ top1_m − δ, plus a floor; (v) agreement: both legs place the item in top-c | (i) bge .60–.80 step .025, gemma .30–.50 step .025; (ii) p ∈ {95, 99, 99.5}; (iii) z₀ ∈ {2, 3, 4, 5}; (iv) δ ∈ {.03, .05, .10}; (v) c ∈ {10, 20, 64} | bge FAQ; Montague & Aslam; Qdrant DBSF; Arampatzis 2009; CombMNZ |

C6 and the second C0 control exist so that position (2) is *tested*, not assumed.

**Protocol notes for the benchmark agent:**

- **Time travel without leakage.**
  - Rebuild the memory store at time T from the transcript `Write`/`Edit` log, with git history as the
    fallback. Git alone is floored at 2026-08-08 and lags the disk by 83 uncommitted changes.
  - Take each note's timestamp at T from that same event log, never from current mtime.
  - Keep chats with ts < T, and drop the replayed session.
  - Pass `now = T`; `ContextHook.BuildContext` already takes `now`.
- **Score gate and ranking separately.**
  - Gate: precision of what is shown, and the empty-output rate on prompts with no true match (abstention).
  - Ranking: hit@3 and MRR per source.
- **Slice by query type:**
  - "latest state" (what is the current X)
  - "evergreen fact"
  - "what did we do recently"
  - "find an old episode"

  AgentIR and LiCoMemory both show recency helping one slice and hurting another. A single average hides
  that.
- **Add a chat dead-zone variant.** Exclude chats younger than {0, 2 h, 24 h} at T, to measure the
  same-day echo. This is inference; no source tests it.

## Pitfalls mapped to memfind

| Pitfall | Where it bites | What to do |
| --- | --- | --- |
| Memory mtime is maintenance time | `Rank` applies recency to memories via last-write time | w_mem ≈ 0 (C3); in the benchmark, take time at T from the Write/Edit log, then git |
| Same-day sibling sessions echo the prompt | Concurrent sessions and agents not under this `sessionId` | Dead-zone variant; near-duplicate cut (MMR) |
| Assistant turns quoting injected memories | Chat hits that duplicate a memory line | Cosine near-dup check against the chosen memory lines, not exact text |
| Exposure-keyed freshness loops | Any "last used" signal taken from hook output | Count only Reads and `show` calls (C5) |
| Superseded facts in old chats | Chat hits contradicting the current note | Inference: down-weight chats older than the last edit of a closely matching memory |
| Unlabelled mixed-model score column | `Similarity` prints the max cosine across legs | Print the model key next to the number, or print rank only |
| RRF k = 60 with two legs | Agreement swamps a confident solo #1 | Grid k in C0; C2(b)/(c) avoid ranks entirely |
| Min-max gives the pool's best a 1.0 | C2(a) on a query with nothing relevant | Gate first (C7); prefer fixed-reference rel′ (C2 b/c) |
| Recency weight quoted without scale | "boost 0.1" is about 6 ranks on RRF (a fresh #7 ties a stale #1) | Always state the weight relative to max or rank-step of the fused score |
| Zero-propensity items in logs | Old hook only ever showed bge's top 3 | Pooled labels; ε-randomise slot 3; interleave |

## Sources

Agent and LLM memory
- Park et al., *Generative Agents*, 2023 — https://arxiv.org/html/2304.03442v2
- LangChain `TimeWeightedVectorStoreRetriever` — https://raw.githubusercontent.com/langchain-ai/langchain/master/libs/langchain/langchain_classic/retrievers/time_weighted_retriever.py
- LlamaIndex node recency postprocessors — https://raw.githubusercontent.com/run-llama/llama_index/main/llama-index-core/llama_index/core/postprocessor/node_recency.py
- mem0 memory decay — https://docs.mem0.ai/platform/features/memory-decay ; https://mem0.ai/blog/introducing-memory-decay-in-mem0
- Chhikara et al., *Mem0*, 2025 — arXiv 2504.19413 (via secondary summaries only)
- Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory*, 2025 — https://arxiv.org/html/2501.13956v1
- Packer et al., *MemGPT*, 2023 — https://arxiv.org/html/2310.08560v2
- Letta archival search — https://docs.letta.com/guides/agents/archival-search
- Zhong et al., *MemoryBank*, 2024 — https://arxiv.org/abs/2305.10250
- LiCoMemory — https://arxiv.org/abs/2511.01448
- Yuan, Zhang, Nazarian, *AgentIR* — https://arxiv.org/abs/2605.25092
- Grofsky, *Solving Freshness in RAG* — https://arxiv.org/html/2509.19376v1
- Gade & Jetcheva, *It's About Time* (TempRALM) — https://arxiv.org/html/2401.13222v1
- Wu et al., *LongMemEval* — https://arxiv.org/abs/2410.10813
- Lia & Mazumder, *Learning What Not to Forget* — https://arxiv.org/abs/2606.20954
- Sumers et al., *CoALA* — https://arxiv.org/html/2309.02427v3

Search engines and fusion
- Elasticsearch function_score — https://www.elastic.co/guide/en/elasticsearch/reference/current/query-dsl-function-score-query.html
- Vespa rank features and configuration — https://docs.vespa.ai/en/reference/rank-features.html ; https://docs.vespa.ai/en/reference/rank-feature-configuration.html
- Solr function queries — https://solr.apache.org/guide/solr/latest/query-guide/function-queries.html
- Cormack, Clarke, Büttcher, RRF, SIGIR 2009 — https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- Bruch, Gai, Ingber, fusion functions, TOIS 2023 — https://arxiv.org/abs/2210.11934
- Weaviate fusion algorithms — https://weaviate.io/blog/hybrid-search-fusion-algorithms
- OpenSearch normalization processor — https://docs.opensearch.org/latest/search-plugins/search-pipelines/normalization-processor/
- Qdrant hybrid queries (DBSF, RRF) — https://qdrant.tech/documentation/concepts/hybrid-queries/
- Arampatzis, Kamps, Robertson, SIGIR 2009 — https://www.e.humanities.uva.nl/publications/2009/aram_wher09b.pdf
- Shtok, Kurland, Carmel, query-drift QPP — https://ir.webis.de/anthology/2009.ictir_conference-2009.30/
- Li & Croft, *Time-based language models*, CIKM 2003; Efron & Golovchinsky, SIGIR 2011 — https://experts.illinois.edu/en/publications/estimation-methods-for-ranking-recent-information/
- Fox & Shaw, *Combination of multiple searches*, TREC-2 1994; Montague & Aslam, CIKM 2001 (not read)
- Manmatha, Rath, Feng, *Modeling score distributions for combining the outputs of search engines*, SIGIR 2001 (not fetched)
- Carbonell & Goldstein, *The use of MMR, diversity-based reranking*, SIGIR 1998 (not fetched)

Embeddings
- bge-small-en-v1.5 model card — https://huggingface.co/BAAI/bge-small-en-v1.5
- FlagEmbedding README — https://github.com/FlagOpen/FlagEmbedding
- EmbeddingGemma model card — https://ai.google.dev/gemma/docs/embeddinggemma/model_card
- Ethayarajh, EMNLP 2019 — https://arxiv.org/abs/1909.00512

Learning from implicit feedback
- Joachims, Swaminathan, Schnabel, WSDM 2017 — https://arxiv.org/abs/1608.04468
- Oosterhuis & de Rijke, SIGIR 2020 — https://arxiv.org/abs/2005.09035
- Wang et al., personal search selection bias, SIGIR 2016 — https://research.google/pubs/learning-to-rank-with-selection-bias-in-personal-search/
- Agarwal et al., WSDM 2019 — https://arxiv.org/abs/1812.05161
- Swaminathan & Joachims, NeurIPS 2015 — https://papers.nips.cc/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html
- Radlinski, Kurup, Joachims, CIKM 2008 — https://cs.cornell.edu/~tj/publications/radlinski_etal_08b.pdf
- Chapelle et al., TOIS 2012 — https://doi.org/10.1145/2094072.2094078

Cognitive science
- Anderson & Schooler 1991 — https://doi.org/10.1111/j.1467-9280.1991.tb00174.x (abstract only)
- ACT-R tutorial account — https://arxiv.org/abs/1306.0125 ; ACT-R personalisation — https://arxiv.org/html/2505.05083v1
- Petrov, ICCM 2006 — https://alexpetrov.com/pub/iccm06 (abstract only; the site's certificate had expired)
- Reiter-Haas et al., RecSys 2021 — https://arxiv.org/abs/2108.02138
- Wixted & Ebbesen 1991 — https://www.psychologicalscience.org/journals/psychological-science/j.1467-9280.1991.tb00175.x/
- Rubin & Wenzel 1996 — https://scholars.duke.edu/publication/651313
- Murre & Dros 2015 — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4492928/
- McClelland, McNaughton, O'Reilly 1995 — https://stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf
- Tulving 1972; Bahrick 1984; Kowald, Pujari, Lex 2017 (cited from recollection, not fetched)
