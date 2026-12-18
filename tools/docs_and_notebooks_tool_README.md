---
deeplabcut:
  last_content_updated: '2026-12-08'
  last_metadata_updated: '2026-12-08'
  ignore: false
---
# Docs & Notebooks Checks Tool

This tool scans DeepLabCut documentation pages and notebooks and produces **two independent signals**:

- **`last_content_updated`**: computed from git history as the date of the last commit that changed the page body or notebook cell sources.
- **`last_verified`**: a human-controlled date indicating the content was verified to work/be accurate.

In addition, the tool can optionally track:

- **`last_metadata_updated`**: when the tool last performed a metadata/normalization write (helps explain “file changed” without implying content changed).
- **`verified_for`**: a human-controlled string indicating what the content was verified against (e.g. `3.0.0rc13`).

The tool is designed to be:

- **Safe by default**: CI should run **read-only** modes (`report` / `check`).
- **Deterministic**: stable outputs and normalized notebook formatting when explicitly requested.
- **Future-proof**: versioned Pydantic schemas (`schema_version`).

---

## What gets scanned

Default include patterns are defined in `tools/docs_and_notebooks_report_config.yml`.
Typical patterns include:

- `examples/COLAB/**/*.ipynb`
- `examples/JUPYTER/**/*.ipynb`
- `docs/**/*.md`
- `docs/**/*.ipynb` (if notebooks are added under docs)

You can further restrict the scan via `--targets`.

---

## Metadata storage locations

### Notebooks (`.ipynb`)

The tool **only** reads/writes **top-level notebook metadata** under the `deeplabcut` namespace.

> [!IMPORTANT]
> It never edits notebook cells, outputs, or execution counts.

Example (excerpt):

```json
{
  "metadata": {
    "deeplabcut": {
      "last_content_updated": "2020-01-01",
      "last_metadata_updated": "2026-03-05",
      "last_verified": "2026-02-20",
      "verified_for": "3.0.0rc13",
      "ignore": false
    }
  }
}
```

> [!NOTE]
> `tier` is intentionally optional and is not auto-populated.

### Markdown (`.md`)

The tool reads/writes YAML frontmatter at the top of the file (if present):

```yaml
---
deeplabcut:
  last_content_updated: 2020-01-01
  last_metadata_updated: 2026-03-05
  last_verified: 2026-02-20
  verified_for: 3.0.0rc13
  ignore: false
---
```

If a doc page has **no** frontmatter, the tool can still report staleness (read-only), and `update` can add/modify metadata when explicitly requested.

---

## How `last_content_updated` is computed

For each commit touching a file, the tool compares the file before and after the commit. The most recent commit with a difference sets the date; adding a file counts as a change. Ignored:

- Markdown frontmatter, and formatting that renders the same: line wrapping, trailing whitespace, escapes, bullet characters, list numbering, indented vs fenced code. Markdown is compared as HTML rendered by `markdown-it-py`, with whitespace collapsed.
- In notebooks, everything except cell types and sources: metadata, outputs, execution counts, JSON formatting. Markdown cells are compared as above; code cells by Python syntax tree, so formatting and comments are ignored.

Commit messages are not read, so metadata-only and normalization commits need no special message, and squash merges are classified by their actual diff. `update --write` and `normalize --write` still print `chore(metadata): update docs/notebooks metadata` as a suggested message.

---

## Commands

### 1) Report (read-only)

Generate a report (does not modify files):

```bash
python tools/docs_and_notebooks_check.py report
```

Writes (by default):

- `tmp/docs_nb_checks/docs_nb_checks.json`
- `tmp/docs_nb_checks/docs_nb_checks.md`

### 2) Check (read-only; may fail)

Run policy checks. By default, CI will not fail unless allowlists are configured.

```bash
python tools/docs_and_notebooks_check.py check
```

The allowlists live in `tools/docs_and_notebooks_report_config.yml`.
They are currently empty, but can help enforce stricter policies once populated (start empty; "ratchet" later).

### 3) Update metadata (write mode; explicit intent)

> [!WARNING]
> `update --write` modifies tracked files. Intended for maintainers (manual), not CI.

#### 3a) Set `last_content_updated` from git

```bash
python tools/docs_and_notebooks_check.py update   --write   --set-content-date-from-git
```

#### 3b) Set verification fields (human-controlled)

```bash
python tools/docs_and_notebooks_check.py update   --write   --targets docs/page.md examples/JUPYTER/foo.ipynb   --set-last-verified today   --set-verified-for 3.0.0rc13
```

> Tip: omit `--targets` to operate on all scanned files.

### 4) Normalize notebooks (explicit churn)

> [!IMPORTANT]
> Notebook normalization rewrites the notebook JSON into a canonical form.
> As such, it is provided as a separate command.

Dry-run (shows which files *would* change):

```bash
python tools/docs_and_notebooks_check.py normalize --targets docs/notebook.ipynb
```

Write:

```bash
python tools/docs_and_notebooks_check.py normalize   --write   --targets docs/notebook.ipynb
```

### 5) TOC coverage (read-only; fails)

`_config.yml` sets `only_build_toc_files: true`, so a page missing from `_toc.yml` is not built and not published. This command fails if any `docs/**/*.md` is neither listed in `_toc.yml` nor marked as intentionally off-TOC:

```bash
python tools/docs_and_notebooks_check.py toc
```

To keep a page out of the TOC on purpose, set its `visibility` to `unlisted`, `archived` or `orphaned` (the `Visibility` values from `tools/docs_and_notebooks_audit.py`):

```yaml
---
deeplabcut:
  visibility: archived
---
```

- **Error** (exit 1): page not in `_toc.yml`, and `visibility` is missing, `online` or invalid.
- **Warning** (exit 0): page in `_toc.yml` but marked `unlisted`, `archived` or `orphaned`.

Pages matching `scan.exclude` in the config are skipped. Under GitHub Actions, issues are also emitted as file annotations and a step-summary table (`--no-step-summary` disables the table).

---

## CI integration

Recommended CI usage:

- Run `report` on PRs and upload the outputs as artifacts.
- Run `check` once allowlists are populated (start empty to avoid failures).
- `toc` runs as a failing step of the main docs build (`.github/workflows/build-main-docs.yml`), on pull requests only. That build is dispatched by intelligent testing when the PR changes docs files.

> [!IMPORTANT]
> Use `actions/checkout` with `fetch-depth: 0` (or sufficiently deep) so `git log` sees history; shallow clones can cause missing or fallback timestamps.

Dependencies required for this tool (install in the CI job):

```bash
pip install pydantic pyyaml nbformat markdown-it-py
```

---

## Troubleshooting

- If you see `content_date_fallback_to_git_touched`, the checkout history is usually too shallow to reach the commit that added the file.
