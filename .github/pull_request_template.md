## What changed
<!-- Views, collectors, or contract changes in this PR. -->

## How to check it
<!-- e.g. `uv run oee mock && uv run oee serve`, then click a stripe in View B. -->

## Checklist
- [ ] `uv run ruff check . && uv run pytest` pass
- [ ] Does not include a personal-branch README (use `scripts/merge_to_main.sh`)
- [ ] If the data contract changed: doc + `contract.py` + writer/validator/mock + `loader.js` updated together, `SCHEMA_VERSION` bumped
- [ ] Touched shared files are mentioned above
