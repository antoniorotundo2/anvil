"""Where the data files are found, with and without a checkout.

The defaults in the CLI name paths relative to the working directory, which is right
inside a clone and names nothing once the package is installed somewhere else. These tests
pin the order of preference, because getting it wrong is not a crash: it is a run that
silently grades against a different copy of the task set than the caller meant.
"""

from __future__ import annotations

from pathlib import Path

from anvil import resources
from anvil.resources import resolve

ROOT = Path(__file__).resolve().parents[1]


def test_an_existing_path_is_used_unchanged(tmp_path):
    """A checkout keeps behaving exactly as before, and an explicit --tasks pointing
    somewhere unusual is never second-guessed."""
    given = tmp_path / "tasks" / "t1_slurm.jsonl"
    given.parent.mkdir()
    given.write_text("{}\n", encoding="utf-8")
    assert resolve(given) == given
    assert resolve(str(given)) == given


def test_a_missing_path_falls_back_to_the_packaged_copy(tmp_path, monkeypatch):
    """The name is one this repository does not have, so the first branch cannot answer:
    the tests run from the checkout, where `tasks/t1_slurm.jsonl` exists and would win."""
    packaged = tmp_path / "data"
    packaged.mkdir()
    (packaged / "t1_installed_only.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(resources, "PACKAGED", packaged)

    assert resolve("tasks/t1_installed_only.jsonl") == packaged / "t1_installed_only.jsonl"


def test_a_path_nobody_can_satisfy_comes_back_as_it_was(tmp_path, monkeypatch):
    """The caller then raises FileNotFoundError naming what the user asked for, rather
    than an internal directory they never mentioned."""
    monkeypatch.setattr(resources, "PACKAGED", tmp_path / "empty")
    monkeypatch.setattr(resources, "CHECKOUT", tmp_path / "no_checkout")
    assert resolve("nowhere/t1_slurm.jsonl") == Path("nowhere/t1_slurm.jsonl")


def test_an_editable_install_finds_the_checkout_it_points_at(tmp_path, monkeypatch):
    """`make install` is editable, so there is no `anvil/data`: the files are only in the
    checkout one level above the package. Run from anywhere else, the CLI default
    `tasks/t1_slurm.jsonl` named nothing and `anvil check --task` ended in a traceback."""
    checkout = tmp_path / "clone"
    (checkout / "tasks").mkdir(parents=True)
    (checkout / "policies").mkdir()
    (checkout / "pyproject.toml").write_text("", encoding="utf-8")
    (checkout / "tasks" / "t1_clone_only.jsonl").write_text("{}\n", encoding="utf-8")
    (checkout / "policies" / "clone_site.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(resources, "PACKAGED", tmp_path / "no_wheel_data")
    monkeypatch.setattr(resources, "PACKAGED_POLICIES", tmp_path / "no_wheel_policies")
    monkeypatch.setattr(resources, "CHECKOUT", checkout)

    assert resolve("tasks/t1_clone_only.jsonl") == checkout / "tasks" / "t1_clone_only.jsonl"
    assert resolve("policies/clone_site.json") == checkout / "policies" / "clone_site.json"


def test_a_directory_that_is_not_this_repository_is_never_read(tmp_path, monkeypatch):
    """Installed from a wheel, one level above the package is site-packages. Whatever sits
    there is not this project's data, and without `pyproject.toml` it is not consulted."""
    stranger = tmp_path / "site-packages"
    (stranger / "tasks").mkdir(parents=True)
    (stranger / "tasks" / "t1_foreign.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(resources, "PACKAGED", tmp_path / "no_wheel_data")
    monkeypatch.setattr(resources, "CHECKOUT", stranger)

    assert resolve("tasks/t1_foreign.jsonl") == Path("tasks/t1_foreign.jsonl")


def test_the_repository_task_files_resolve_to_the_repository(tmp_path):
    """Inside this checkout the fallback must never fire: every published number was
    measured against `tasks/`, and quietly reading a packaged copy instead would be a
    different task set with the same name."""
    root = Path(__file__).resolve().parents[1]
    for name in ("t1_slurm.jsonl", "t2_repair.jsonl", "retrieval_corpus.jsonl"):
        given = root / "tasks" / name
        assert resolve(given) == given


def test_the_example_policy_travels_like_the_task_files(tmp_path, monkeypatch):
    """`--policy policies/reference_cluster.json` is the command the README prints, and from
    a wheel it failed on a missing file: the policy is a `.json` under `policies/` and the
    packaging glob only ever covered `tasks/*.jsonl`. Found by installing from the repository
    URL and running what the README says, which is the only way that class shows up.
    """
    from anvil import resources

    shipped = tmp_path / "policies"
    shipped.mkdir()
    # A name the checkout does not have, or the first rule would answer and prove nothing:
    # a path that exists is always used unchanged, which is what keeps a clone behaving as
    # it always has.
    (shipped / "some_site.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(resources, "PACKAGED_POLICIES", shipped)

    assert resources.resolve("policies/some_site.json") == shipped / "some_site.json"
    assert resources.resolve("policies/reference_cluster.json") == Path(
        "policies/reference_cluster.json"
    ), "the checkout must still win over the packaged copy"


def test_every_oracle_reads_its_reference_the_same_way(tmp_path, monkeypatch):
    """T2's oracle opened its reference path directly while T1's and T3's resolved theirs, so
    `anvil repair --model oracle` (the command the README prints) came back as a
    FileNotFoundError traceback from an installed package and worked fine in a checkout.

    All three are built here, not just the one that broke: the defect is a reader that skips
    `resolve`, and it was found by running the documented command from a wheel rather than by
    reading the code, which is a check nothing in the suite performed.
    """
    from anvil.models import build_model, build_recipe_model
    from anvil.repair import build_repair_model
    from anvil.schema import RecipeTask, Task

    packaged = tmp_path / "data"
    packaged.mkdir()
    # The real files under names this checkout does not have, so `tasks/` cannot answer and
    # the packaged copy is the only source. Copied rather than synthesised: the oracles match
    # a generated prompt against the task prompt, and a stub would pass without exercising it.
    for real, boxed in (
        ("t1_slurm", "t1_boxed"),
        ("t1_reference", "t1_boxed_reference"),
        ("t3_apptainer", "t3_boxed"),
        ("t3_reference", "t3_boxed_reference"),
    ):
        (packaged / f"{boxed}.jsonl").write_bytes((ROOT / "tasks" / f"{real}.jsonl").read_bytes())
    monkeypatch.setattr(resources, "PACKAGED", packaged)

    t1_tasks = Task.load_jsonl("tasks/t1_boxed.jsonl")
    t3_tasks = RecipeTask.load_jsonl("tasks/t3_boxed.jsonl")

    oracles = [
        build_repair_model("oracle", "tasks/t1_boxed_reference.jsonl", t1_tasks),
        build_model("oracle", "tasks/t1_boxed.jsonl"),
        build_recipe_model("oracle", "tasks/t3_boxed.jsonl"),
    ]
    prompts = [t1_tasks[0].prompt, t1_tasks[0].prompt, t3_tasks[0].prompt]
    for oracle, prompt in zip(oracles, prompts, strict=True):
        assert oracle.generate(prompt)[0].strip(), type(oracle).__name__


def test_the_shipped_policy_is_declared_for_packaging():
    """The lookup above only helps if the file is in the wheel. Pinned beside the task-file
    pattern, since the two travel by the same mechanism and broke for the same reason."""
    import re

    body = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = body.split("[tool.setuptools.package-data]", 1)[1]
    line = re.search(r'"anvil\.policies"\s*=\s*\[([^\]]*)\]', section)
    assert line, "the shipped policy is no longer declared as package data"
    assert re.findall(r'"([^"]+)"', line.group(1)) == ["*.json"]
    assert {p.suffix for p in (ROOT / "policies").iterdir() if p.is_file()} == {".json"}
