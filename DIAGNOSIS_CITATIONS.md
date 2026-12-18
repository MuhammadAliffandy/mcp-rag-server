# Citation pipeline diagnosis

## What the DGX results establish

The synthetic model check passed, while the real-PDF check failed first on trial/detail text and then on a citation/year conflict. This establishes that a syntactically valid response is insufficient for this pipeline. The subsequent diagnostic screenshot exposed the exact rejected fields: `N Engl J Med 2023;388:2444–55.` with year 2023, and `Journal of Crohn's and Colitis, 2024, 18, 1976–1986.` with year 2024. These are journal/volume/page citations rather than the required society/author/trial form. The second citation also triggered an erroneous year conflict because its page numbers were parsed as years.

## Design gaps in the earlier implementation

1. The model writes overlapping bibliographic information in separate fields: a quote ID, a citation string that may contain a year/trial name, and a separate year. Schema validity does not ensure these values refer to the same publication. Source-specific year enums narrow the choices but do not make metadata authoritative.
2. `source_years()` collects all years found in the first two PDF pages and retrieved page. Those can include print publication, online publication, trial dates and cited references. Presence in that set does not identify the publication year.
3. Tier 4 filenames are treated as sufficient reason to request a trial name. The catalogue does not verify study design or store a reviewed trial identity. A locally selected Q1.1 source is an early-ultrasound observational cohort article, so a mandatory named-trial field can invite an unsupported value.
4. Q1.1 retrieval ranks lexical matches for `mayo severity`. The inspected local selection contains an ECCO scoring guideline alongside therapy studies and a meta-analysis. Their citation formatting can be correct while their relevance to the scoring question still needs review.
5. Previous local tests validated deterministic rules, mock-model contracts, transport serialization and hand-selected correct citations. They did not reproduce the exact failed outputs from the DGX model. The local test count must not be treated as evidence of live model success.

## Directly reproduced with the local source PDFs

The local Q1.1 audit found these concrete contaminations of year candidates:

- The Mirikizumab paper is published in 2023, but its PDF also contains “Downloaded from nejm.org on January 8, 2026”. Both 2023 and 2026 become candidates.
- The fecal-microbiota meta-analysis PDF contains print/online dates and a January 2026 download stamp; the candidate set includes 2010, 2015, 2021, 2022, 2023 and 2026.
- The early-ultrasound article header gives 2024 and the page range 1976–1986. The generic four-digit matcher also treats page numbers and the 2026 download stamp as candidate years: 1976, 1977, 1984, 1986, 2024 and 2026.

Thus even a model obeying the current schema can pick a non-publication year. A 2026 date is not globally invalid: STRIDE-III itself is a 2026 publication. Removing every download-year value without verifying publication metadata would introduce another error.

The local raw audit is `eval_results/diagnostics/local_source_audit.json`. A separate regression reproduces both screenshot error classes using an explicitly labelled simulated response with a trial shorthand and a conflicting citation-year string. This reproduces the validator behavior, not the unseen DGX output. The later diagnostic screenshot supplies two concrete rejected citation strings; these are now regression cases. The full remote JSON is still needed to assert the result of all original evidence entries and attempts.

## Diagnostic capture, rather than another parser relaxation

`diagnose_report_sources.py` captures the actual Q1.1 source passages and bibliography, file hashes, model request schema/messages, raw responses, non-secret runtime versions and per-evidence validation outcomes. It never loads the patient workbook. Each attempt is persisted even when the overall model check fails; a later failure does not erase the earlier response.

```bash
python -u diagnose_report_sources.py --run-model
```

The terminal prints the diagnostic path and the exact failed citation, its year field, source filename/page and available source years. The artifact is under the ignored `eval_results/diagnostics` directory. It is diagnostic material, not a patient report and not a production validation pass.

After transferring the diagnostic JSON back to the local workspace, its failure can be rechecked without calling Ollama or rereading a changed corpus:

```bash
python diagnose_report_sources.py --replay /path/to/citations_TIMESTAMP.json
```

The default output is a separate `_replayed.json` file. With no flags the tool performs a local source audit only and does not call a model.

## Implemented resolution after diagnosis

`PineBioML/report/reviewed_references.json` now stores reviewed authority, publication year, named trial (when one exists), study kind and front-matter proof excerpts for the 35 unique source PDFs currently selected across all 18 questions. `source_references.py` checks those proof excerpts against each PDF before returning metadata. Journal issue/print year is used when shown; online-only publications use their online publication year. A source whose front matter no longer matches is rejected rather than falling back to model guesses.

For these sources the live model evidence schema requests only `quote_id` and `statement`. Python attaches the original quotation and the corresponding reviewed citation/year. Runtime code rejects attempts to override bibliographic fields. Historical captures remain independently checkable: their original citation/year values are validated, not silently replaced. The two journal-style references seen in the screenshot can be mapped to the correct reviewed author/trial form after exact source verification. Page ranges are not treated as competing publication years.

Patient reports preflight the metadata for all 18 question retrievals before any model call. Missing references are listed together. A source labelled Tier 4 that is actually observational carries an explicit classification-review flag; no trial name is invented. This does not resolve source relevance or clinical recommendation quality, which still require review.

Local verification matched all 35 records against actual PDF front matter and replayed the two screenshot-transcribed evidence values. These checks are not a replay of the unavailable full DGX trace and are not a live Ollama/clinical acceptance test.

## Next DGX step: offline replay first

```bash
git pull --ff-only
conda activate colonosense
python -u diagnose_report_sources.py --replay-latest
```

This reads the last captured model diagnostic, writes a separate `_replayed.json`, and calls no model. Replay uses the exact quote candidates from the saved request instead of reranking them under a potentially different category. `capture_status` retains the historical outcome while `status` and `replay_status` describe validation under the current code.

Only after the captured responses pass this check should live report generation be tried again. The clinical recommendations and evidence entailment remain unvalidated until reviewed on actual generated reports.

## Q1.2 source-coverage failure

The later DGX run completed Q1.1 and failed the exact-once coverage check in Q1.2. An array with N entries does not guarantee N distinct sources; the screenshot alone does not expose which source was repeated or omitted. Reviewed-source output is now keyed by required source slots. Each slot owns its quote-ID enum and cannot select another source's quote. The canonical report format remains an array after strict slot validation. Regression tests cover missing slots, duplicate selections, cross-source IDs, duplicate JSON keys, retry diagnostics and the real LangChain request serializer with a mock HTTP endpoint. These tests do not establish live Ollama success or clinical entailment.

## Transport timeout after schema validation changes

A later screenshot shows `openai.APITimeoutError`, which is a transport/response-wait failure rather than a citation rejection. The prior local-model client allowed a 180-second timeout with two SDK retries, while reviewed-source requests still contained long bibliographies that the model no longer needed. Neither fact by itself proves the DGX service's root cause; service/GPU state was not observed directly.

The report path now uses compact source context, an explicit configurable timeout, zero hidden transport retries, question-scoped failure messages, waiting heartbeats and atomic validated-block checkpoints. Local tests simulate real OpenAI/httpx timeout wrapping, verify one underlying request with retries disabled, and exercise failure/resume without repeating completed questions. A real-source context-size audit verifies that no quote candidate was removed. Live DGX throughput and clinical quality still require verification.
