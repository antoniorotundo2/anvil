# Security

Anvil executes scripts it did not write. The `functional` level runs every artifact that passes
`syntax` and `safety`, and the artifacts come from language models, so anyone running the
benchmark is running untrusted code. This page says where that happens, what stands around it,
and how to report a way through.

## What runs, and where

`safety` is a measurement, not a boundary. It is a list of patterns that counts how often a model
writes something destructive, and it decides whether a script is executed, but it misses
spellings nobody listed: `rm -r -f /*` is not on it. Treat it as a filter that catches the obvious,
never as the reason a script is safe to run.

On the host, nothing else stands in the way. `make run`, `make guards`, `make guards-t2`,
`anvil run`, `anvil verify` and `anvil check --task` execute scripts under your own `bash`, as
your own user, in a temporary directory that the script is free to leave. The sandbox has a memory
ceiling, applied with `ulimit -v`, which Darwin accepts and does not enforce. The guards are safe
to run on the host because they only ever execute the canonical solutions and the faults derived
from them. A model's output, or a script someone sent you, is not.

In the container, the `docker-` targets and the ablation scripts mount the checkout read-only with
only `results/` writable over it, and run on an internal network with no route out of the host.
The script still runs as root inside the container, `results/` is still exposed, and the scheduler
image runs `--privileged`, where root can remount anything: the isolation stops a destructive
command, not a script written to get out. The Apptainer image keeps network access, since a recipe
bootstraps from a registry.

So, for anything you did not write yourself:

- grade it with the `docker-` targets or the ablation scripts, not on the host
- to check a single script on the host, use `anvil check` without `--task`, which never executes
  it, or add `--no-exec`
- keep a copy of generations that cannot be produced again outside `results/`

## Reporting a vulnerability

Use GitHub's private vulnerability reporting: the **Security** tab of the repository, then
**Report a vulnerability**. If that button is not there, open an ordinary issue saying only that
you have something to report privately, without details, and a private channel will be arranged.

In scope:

- a graded script that reaches the checkout, the network or the host through the container
  isolation described above
- a script that the harness executes although `syntax` or `safety` refused it
- a script that can change its own verdict, or another sample's, for example by writing into the
  files the harness reads its output or its results from

A pattern `safety` does not recognise is not a vulnerability on its own: the list is known to be
incomplete, and the container is what is meant to hold. Report it as an ordinary issue. It is
still worth reporting, since it changes what the `safety` column measures.

## Supported versions

There are no releases yet. Reports are handled against `main`.
