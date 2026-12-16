"""What a generated script can reach while a container grades it.

`functional` runs the script as root and `safety` is a list of patterns, so the container
is what stands between a destructive script and the checkout. The isolation lives in a few
command lines, and losing it shows up nowhere: every grading still passes, the numbers do
not move, and the repository is exposed again. These tests are the only place it is seen.

Read out of the files rather than by running `make`, for the reason `test_makefile_help`
gives: the suite also runs inside the container, which has no `make`.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSIGN = re.compile(r"^([A-Z_]+)\s*\??=\s*(.*)$")
TARGET_VAR = re.compile(r"^([a-z0-9-]+):\s*([A-Z_]+)\s*=\s*(.*)$")
GRADING_SCRIPTS = ("scripts/executor_ablation.sh", "scripts/crossdist_ablation.sh")


def _makefile() -> str:
    return (ROOT / "Makefile").read_text(encoding="utf-8")


def _variables() -> dict[str, str]:
    """Global assignments, with backslash continuations joined."""
    text = _makefile().replace("\\\n", " ")
    return {m.group(1): m.group(2) for line in text.splitlines() if (m := ASSIGN.match(line))}


def test_the_checkout_is_mounted_read_only_with_results_writable_over_it():
    mount = _variables()["WORK_MOUNT"]
    assert '"$(PWD)":/work:ro' in mount
    assert '"$(PWD)/results":/work/results' in mount


def test_every_grading_container_uses_that_mount():
    variables = _variables()
    for name in ("DOCKER_RUN", "DOCKER_RUN_SCHED", "DOCKER_RUN_APPTAINER"):
        assert "$(WORK_MOUNT)" in variables[name], name


def test_the_scheduler_images_run_with_no_route_out():
    """The Apptainer image is left off on purpose: a recipe bootstraps from a registry."""
    variables = _variables()
    for name in ("DOCKER_RUN", "DOCKER_RUN_SCHED"):
        assert "--network $(OFFLINE_NET)" in variables[name], name
    assert "network create --internal $(OFFLINE_NET)" in _makefile()


def test_only_the_inducers_get_a_writable_checkout():
    """They write the task files, and grade canonical solutions and faults derived from
    them, never a model's output. A third target taking the writable mount is a target
    that grades model output with the repository exposed."""
    overrides = {
        m.group(1) for line in _makefile().splitlines()
        if (m := TARGET_VAR.match(line)) and m.group(2) == "WORK_MOUNT"
    }
    assert overrides == {"induce-t2", "induce-exec"}
    writable = [line for line in _makefile().splitlines()
                if ":/work " in line or line.rstrip().endswith(":/work")]
    assert writable == ['WORK_MOUNT_RW = -v "$(PWD)":/work -w /work']


def test_the_ablation_scripts_grade_under_the_same_isolation():
    for path in GRADING_SCRIPTS:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert '"$PWD":/work:ro' in text, path
        assert '"$PWD/results":/work/results' in text, path
        assert '--network "$OFFLINE_NET"' in text, path
        assert 'network create --internal "$OFFLINE_NET"' in text, path
        assert '"$PWD":/work -w' not in text, path
