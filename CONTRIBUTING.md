# How we work

## Branches

```
main                    shared structure, contract, integrated work. Always runs.
 ├── dev/channels-tokens   Track 1 personal branch (long-lived)
 └── dev/emergence-quant   Track 2 personal branch (long-lived)
```

Each personal branch has its own `README.md` (the track guide). **That README
never goes to `main`**, and the scripts below handle this for you.

## Daily loop (on your branch)

```bash
./scripts/sync_main.sh     # pull the latest main into your branch (keeps your README)
# ... work, commit often ...
git push
```

Run `sync_main.sh` at least every couple of days and always right after the
other person's work lands on `main`. Small, frequent syncs mean trivial merges.

## Getting your work onto main (at least weekly)

```bash
./scripts/merge_to_main.sh
```

This syncs with main, runs lint + tests, creates a short-lived `pr/<branch>-<date>`
branch that restores main's README, pushes it, and opens a pull request (with
`gh`, if installed; otherwise it prints the URL). The other person skims and
approves; merge with **"Create a merge commit"** (not squash, since squashing makes
later syncs conflict). Delete the `pr/...` branch after merging.

## Ownership (what keeps merges painless)

Each file has one owner. Edit your own files freely. For files you do not own,
open a small PR or message your partner.

| Owner | Files |
|---|---|
| **Shared** (PR to `main`, both review) | `docs/data_contract.md`, `contract.py`, `export.py`, `validate.py`, `mock.py`, `hooks.py`, `checkpoints.py`, `config.py`, `probe_io.py`, `cli.py`, `visualization/js/{state,loader,scales,colors,tooltip}.js`, `style.css`, `pyproject.toml` |
| **Track 1** | `probe.py`, `stats.py`, `tokens.py`, `views/channel_matrix.js`, `views/trajectory.js`, `views/tokens.js`, their tests |
| **Track 2** | `quant.py`, `perplexity.py`, `pilot.py`, `run.py`, `views/emergence.js`, `views/quant_impact.js`, `main.js`, `index.html`, their tests |

Small shared additions (a helper in `colors.js`, a new state field) are fine
directly on your branch, just mention them in the PR description.

### Changing the data contract

The contract is the interface between the pipeline and the views. Change
`docs/data_contract.md`, `contract.py`, the writer/validator/mock, and
`loader.js` **together in one PR to main**, bump `SCHEMA_VERSION`, and tell your
partner to sync. Never change the format on one side only.

## Conventions

- Python: `uv run ruff format .` and `uv run ruff check .` before committing.
  Add a test for anything numeric (e.g. compare a collector against a
  hand-computed numpy result on random input).
- JS: ES modules, no build step, D3 v7 via the global `d3`. Views export
  `createXView(el, { data, state })`, read from `data` (`loader.js`), write to
  `state` only, and never import another view.
- Colors from `colors.js` and CSS variables only (no raw hex in views) so light and
  dark mode both work.
- Large outputs (checkpoints, probe set, real datasets) stay out of git.
- Commit messages: imperative, short (`Add canvas rendering to channel matrix`).
