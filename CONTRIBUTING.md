# Contributing

Anvil is a measuring instrument, and most of what follows exists because a change to an
instrument can move numbers that were already published without looking like it did. A pull
request is welcome for a bug, a task, a model, or a correction to the documentation; the sections
below say what each one needs.

## Setting up

```
make install
make docker-build
```

The first builds `.venv/` with the development tools. The second builds the verification image,
which is where every published number was graded: on the host `submittability` is skipped unless
SLURM is installed, and `functional` runs under whatever `bash` and coreutils the machine has.

## Before opening a pull request

```
make test && make lint && make guards && make guards-t2
```

All four must pass; CI runs the same and more. If the change touches verification, the container
or the scheduler, also run the container targets CI runs, at least:

```
make docker-test docker-run docker-repair
```

The guards are the part to read if something fails. The oracle must score 1.0 and the broken
model 0.0 strict: if the oracle drops, the benchmark is broken, not the model.

## Changes that invalidate published numbers

Two digests travel with every report, and a change that moves either makes new results
incomparable with every result before it:

- `verifier_sha` is taken over the raw bytes of `anvil/verifier.py` and `anvil/parse.py`, so it
  moves when a comment moves
- `tasks_sha` is taken over the task file, and `anvil verify` refuses generations whose digest
  does not match; `dataset/MANIFEST.json` records it, and `make test` fails when the two disagree

Neither is a reason not to make the change. Say in the pull request that it moves one of them,
and expect the published cells to be graded again before it is merged. Measured values are never
edited by hand: `leaderboard/entries/` is written by `./scripts/leaderboard.py import`,
`docs/LEADERBOARD.md` by `./scripts/leaderboard.py render`, and the paper's data by
`./scripts/paper_data.py`.

## Adding a task

See [Adding tasks](README.md#adding-tasks). A task needs a canonical solution, or `make guards`
fails. New tasks go in a file of their own rather than in `tasks/t1_slurm.jsonl` or
`tasks/t2_repair.jsonl`, whose records are the denominators of every published T1 and T2 figure;
[DATASET.md](docs/DATASET.md) describes the sets that were added that way.

## Adding a model to the leaderboard

See [Getting on it](docs/LEADERBOARD.md#getting-on-it). Grade in the container and include the
generations files with the result files, so that the cells can be graded again when the verifier
changes.

## Style

- Python 3.10 or later, type hints throughout, dataclasses rather than dicts for structured data
- `ruff` with the rules in `pyproject.toml`, 100-character lines
- docstrings and comments that say why: the constraint, the bug that was found, the tradeoff
- English everywhere, code and documentation alike
- commit messages as a short lowercase phrase of at most 50 characters, with no prefix and no
  final period, such as `fix empty array bug`

## Security

Anvil runs scripts written by language models. Read [SECURITY.md](SECURITY.md) before grading
output you did not produce yourself, and use it to report a way through the isolation rather than
an ordinary issue.
