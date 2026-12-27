# Contributing

## Setup

```bash
scripts/setup
```

## Validate changes

```bash
scripts/check
```

The full check runs Ruff, mypy, yamllint, and pytest.

## Local Home Assistant testing

```bash
scripts/run-docker
```

After changes under `custom_components/llm_sandbox`, restart Home Assistant:

```bash
docker restart home-assistant
```

## Pull request expectations

- Keep the Monty sandbox boundary intact: safe snapshot-derived facades only.
- Add or update tests for changed behavior.
- Keep README, translations, manifest metadata, scripts, and tests aligned with source changes.
- Run `scripts/check` before submitting.

## Commits and releases

Use Conventional Commits for pull request titles. Pull requests squash-merge into `main`, and Release Please reads merged commit subjects to version and tag releases.

- `fix:` and `fix(deps):` trigger a `patch` release.
- `feat:` triggers a `minor` release.
- `!` (for example, `feat!:`) or a `BREAKING CHANGE:` footer triggers a `major` release, including before `1.0.0`.
- Plain `docs:` and `chore:` commits do not normally trigger a release.

Release Please starts at `v0.1.0` and then creates automated GitHub Releases for HACS. This repository does not publish to PyPI, npm, or other external package registries.

## Dependency updates

Renovate manages routine dependency updates on a weekly schedule (Monday UTC):

- Safe `minor` and `patch` updates wait at least 7 days after release, group into one pull request, and auto-merge after all required checks pass.
- Updates known to break compatibility (such as `pydantic-monty` newer than `0.0.18`) do not auto-merge.
- `major` updates wait for Dependency Dashboard approval and manual merge.
- Security updates bypass the weekly schedule, 7-day wait, grouping, and dashboard approval. Compatible `minor` and `patch` updates to direct dependencies auto-merge after required checks pass. Security fixes that change only a lockfile or require a `major` update need a manual merge.
