# Citation pipeline diagnosis

## What the DGX results establish

The synthetic model check passed, while the real-PDF check failed first on trial/detail text and then on a citation/year conflict. This establishes that a syntactically valid response is insufficient for this pipeline. The screenshots do not include the actual rejected citation strings, selected source IDs or years, so their exact mismatch cannot be determined from those screenshots alone.

## Confirmed design gaps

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

The local raw audit is `eval_results/diagnostics/local_source_audit.json`. A separate regression reproduces both screenshot error classes using an explicitly labelled simulated response with a trial shorthand and a conflicting citation-year string. This reproduces the validator behavior, not the unseen DGX output. The actual remote rejected strings still require capture.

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

## Resolution to assess against the captured failure

The durable design is a reviewed source-reference catalogue: source ID, title, issuing society/first author, publication year, study type and a trial name only when one actually exists. Each metadata value must retain its original-source provenance. The model should select an evidence/reference ID and write a supported statement; code should attach the corresponding bibliographic fields. Missing or conflicting metadata should be reported in preflight before patient report generation, not guessed or papered over by increasingly permissive citation parsing.

Before implementing that change, replay the captured DGX output to establish which source, citation segment and year conflict actually occurred. Then add that exact case as a regression and validate the reviewed metadata against the PDF. Source relevance and clinical entailment remain separate checks.

No production citation validator is relaxed by the diagnostic-only change accompanying this document.
