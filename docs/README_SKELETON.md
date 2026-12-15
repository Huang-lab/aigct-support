# <repo-name>

<One sentence: what question this answers or what the tool does.>

- **Status:** in development | frozen for manuscript | maintained
- **Contact:** <name> (<email>)
- **Data:** see [data/README.md](./data/README.md)

## Run order

```sh
pip install -e '.[dev]'
python llm_vep/submit_variants.py --help
python llm_vep/compare_runs.py --help
```

## Layout

```
src/        tested primitives
steps/      numbered drivers (run order = filename)
tests/      unit tests
docs/       DESIGN_DECISIONS.md (why), PSEUDOCODE.md (how)
results/    frozen, dated outputs only
```

## Known gaps

<Be honest here. A documented gap is a collaborator's saved afternoon.>

## Conventions

[CONVENTIONS.md](./CONVENTIONS.md), [AGENTS.md](./AGENTS.md).
