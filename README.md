<!-- markdownlint-disable-next-line MD041 -->
<div align="center">

# Assist Agent Sandbox

**Ask Home Assistant what changed, how often, and how much energy you used.**

[![Home Assistant 2026.12.3 or later](https://img.shields.io/badge/Home%20Assistant-2026.12.3%2B-096482)](https://www.home-assistant.io/)
[![HACS 2.0.0 or later](https://img.shields.io/badge/HACS-2.0.0%2B-096482)](https://hacs.xyz/)
[![Validation status](https://img.shields.io/github/actions/workflow/status/bradsjm/hacs-llm-sandbox/validate.yml?branch=main&label=checks&color=096482)](https://github.com/bradsjm/hacs-llm-sandbox/blob/main/.github/workflows/validate.yml)
[![License](https://img.shields.io/github/license/bradsjm/hacs-llm-sandbox?color=096482)](LICENSE)

**[Install with HACS](#install-with-hacs)** · [Examples](#examples) · [Configuration](#configuration) · [How It Works](#how-it-works) · [Docs](https://bradsjm.github.io/hacs-llm-sandbox/)

![Example: the garage door opened twice and is still open. The recorded states were closed, open, closed, open.](docs/garage.svg)

</div>

Keep built-in Assist for everyday questions and device control. This custom integration lets your conversation
agent combine current states with recorded history, Logbook activity, and Energy dashboard data. The agent can
run short Python calculations locally, so you do not need to write a script for each question.

**Experimental preview.** The sandbox is read-only by default. This guide describes the `main` branch. See
[`CHANGELOG.md`](CHANGELOG.md) and [GitHub Releases](https://github.com/bradsjm/hacs-llm-sandbox/releases) for
release history. [Upgrading an existing installation?](#upgrading)

## Install with HACS

You need **Home Assistant 2026.12.3+** (Python 3.14.2+), **HACS 2.0.0+**, and an Assist conversation agent
that supports Home Assistant tools. Enable **Recorder** for the first example.

1. In HACS, add `https://github.com/bradsjm/hacs-llm-sandbox` as a **Custom repository** of type **Integration**.
2. Install **Assist Agent Sandbox** in HACS.
3. Restart Home Assistant.
4. Go to **Settings → Devices & services → Add integration** and select **Assist Agent Sandbox**.
5. Confirm the **Name** and **Assistant scope**. The integration supports one entry for `conversation`.
6. In your conversation agent settings, enable **Assist Agent Sandbox** alongside **Device control**.
   If you chose a different name in step 5, select that name instead.

> [!WARNING]
> **The sandbox does not redact attribute values.** Your model provider can receive sensitive data from visible
> entities. Check Assist exposure and [visibility restrictions](#configuration) before you ask a question.
> Exclude entities that contain access codes, tokens, or personal data.

### Try It in Assist

With at least one recorded light exposed to Assist, ask:

> Which lights are on now and have switched on more than twice in the last hour?

If your agent shows tool calls, look for `execute_home_code`. It can check the lights that are on now and count
how often each switched on. An empty list can be correct. If the agent makes no tool call, check step 6.

## Examples

| Ask Assist                                                                                             | What the agent can use                                                  |
| ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| Which lights are on?                                                                                   | Built-in Assist. No sandbox needed.                                     |
| Did the garage door open after 10 p.m. last night? Show me the timeline.                               | `get_logbook` for activity or `get_history` for state changes.          |
| What was the average bedroom humidity over the last day? Is it rising?                                 | `get_statistics` for hourly measurements and trends.                    |
| How much grid energy did we use this week compared with last week? Which tracked device used the most? | `get_energy` for dashboard totals and comparisons.                      |
| Which living room lights are on, and which device there draws the most power?                          | `execute_home_code` to match rooms, states, and power sensors.          |
| Which Zigbee devices have no area assigned?                                                            | `execute_home_code` to check visible devices against the area registry. |

**Choose a model that can call tools and write Python.** Options include OpenAI, Google Gemini, Anthropic,
and capable local models such as `gpt-oss-20b`. Model quality affects tool selection, code, and interpretation.
Tool descriptions, inventory, and large results can increase token use and cloud costs.

<details>
<summary><b>Tool availability, query limits, and routing</b></summary>

The agent can use `execute_home_code` whenever the entry is loaded. **Recorder** enables the other tools:

- **`get_history`** returns up to 24 hours of raw changes. Summaries and numeric analysis cover up to 30 days.
  Use `aggregate` for transitions or time in a state. Numeric queries support `value_operations`, `group_by`,
  `bucket`, `where`, `order_by`, and `limit`. Analytics include the visible `scope.entity_ids` even for no matches.
- **`get_statistics`** reads up to 30 days of long-term statistics (`mean`, `min`, `max`, `state`, `sum`).
- **`get_logbook`** also requires **Logbook**. It returns up to 24 hours of activity. Successful pages include
  sorted visible `scope.entity_ids`, even on empty pages and continuation pages.
- **`get_energy`** also requires a **configured Energy dashboard**. It covers grid imports and exports, solar,
  batteries, gas, water, tracked devices, costs, compensation, prices, rates, forecasts, comparisons, and trends.
  If no configured source is visible to the assistant, the tool returns a structured error.

Use built-in Assist first. For direct reads, specify the scope in the matching tool instead of making a separate
call to discover entities. Independent reads can run in parallel. Use one `execute_home_code` call to combine
sources, calculate a result, or decide whether to take an action. Avoid fetching the same data twice.

</details>

## Configuration

Open **Configure** on the integration entry. Start with actions off. This setting controls only sandbox calls;
it does not disable built-in Assist actions.

<details>
<summary><b>Visibility restrictions</b></summary>

| Option                              | Default | Effect                                                                         |
| ----------------------------------- | ------- | ------------------------------------------------------------------------------ |
| Restrict to Assist-exposed entities | On      | Only entities exposed to Assist can appear.                                    |
| Exclude hidden entities             | On      | Skip entities hidden in the registry.                                          |
| Exclude configuration entities      | On      | Skip entities in the `config` category.                                        |
| Include all diagnostic entities     | Off     | Include only selected diagnostic device classes unless you enable this option. |

Visibility filters limit what the model can see. They do not isolate code from Home Assistant.
[How It Works](#how-it-works) explains that boundary.

</details>

<details>
<summary><b>Action restrictions and execution limits</b></summary>

**Actions can operate real devices.** Restrict service domains before you enable actions. The model can make
several service calls in one run.

| Option                              | Default | Effect or range                                                                                      |
| ----------------------------------- | ------- | ---------------------------------------------------------------------------------------------------- |
| Enable actions on visible entities  | Off     | Reject all sandbox service calls until enabled.                                                      |
| Allowed service domains for actions | Empty   | **Empty allows all domains** when actions are on. Limit this to domains such as `light` or `switch`. |
| Maximum execution time (seconds)    | 12      | 3 to 30 seconds.                                                                                     |
| Maximum service calls per request   | 32      | 1 to 100 calls dispatched to Home Assistant.                                                         |

</details>

<details>
<summary><b>Prompt profiles</b></summary>

Change **Prompt → Base prompt profile** to adjust the instructions the model receives. All profiles have the
same tools and safety limits.

| Profile            | Guidance                                                             |
| ------------------ | -------------------------------------------------------------------- |
| Guided             | Explicit tool selection and short examples.                          |
| Balanced (default) | Tool selection and execution instructions without tutorial examples. |
| Frontier           | Compact instructions for models that need less guidance.             |

</details>

## How It Works

**Each tool call starts with a fresh snapshot.** The integration copies states and registry records and applies
your visibility settings. For code, it also supplies a service catalog. If a service changes a device, the
snapshot still shows its earlier state. The agent must call the tool again to see the change.

**Python runs locally in [Monty](https://github.com/pydantic/monty).** This isolated interpreter runs a subset
of Python and accepts only `json`, `math`, and `re` imports. Code sees frozen records. It cannot access live
Home Assistant objects or registries, the event bus, authentication, configuration files, the filesystem,
the network, or operating system and process APIs.

**Home Assistant handles enabled actions.** Before it dispatches a service call, the integration checks the
service, allowed domain, visible targets, response mode, and remaining call limit. Dispatched calls count even
if they fail or time out. Reads and calls blocked before dispatch do not count.

<details>
<summary><b>Snapshot records, Python corrections, and architecture diagram</b></summary>

`execute_home_code` can read entity, device, area, floor, label, and category registries. Snapshot records and
`llm_context` support read-only access such as `state.get("state")`, `state.get("attributes")`, and
`llm_context.keys()`. They have no mapping methods that change the data.

Before execution, the integration can correct common mistakes such as a missing `await`, an imported `datetime`,
or a missing `result =`. If the tool suggested or resolved an entity ID earlier in the conversation, it can
prefer that entity while it remains visible. It reports changes to remembered literal IDs in `resolutions`.

![How the integration filters snapshots, corrects Python, isolates execution, and checks service calls.](artifacts/overview.png)

</details>

<details>
<summary><b>Python calls and read-only SQL</b></summary>

State, registry, configuration, and service catalog reads are synchronous. Use `await` for these calls:

- `await hass.history(...)` returns a flat list of `{entity_id, when, state, value}` rows or flat analytics
  dictionaries. It omits the `get_history` wrapper, cursor, and window. Raw results stop at 1,000 rows.
  The tool reports truncation in `overflow.history` and adds a note.
- `await hass.energy(...)` returns the same data as `get_energy`. The integration queries a fresh, filtered
  Energy catalog outside Monty. It excludes raw config entry IDs and hidden or external statistic IDs from Monty.
- `await hass.logbook(entity_ids=None, hours=None)` requires Recorder and Logbook. It returns the newest 200
  entries in chronological order for up to 20 visible entities over 24 hours. It has no cursor.
- `await hass.services.async_call(...)` requests a service call subject to the action restrictions.
- `await hass.query(sql, hours=N)` runs read-only SQL on a new in-memory SQLite database for each run.
  **It does not query the live Recorder database directly.**

SQLite exposes visible `states`, recorded `history`, hourly `statistics`, and five-minute `statistics_short_term`.
Use `json_extract()` on `states.attributes` to read JSON values. The integration loads history and statistics
only when a query references them. Limit the scope with `entity_ids`, `area_id`, `floor_id`, `device_id`,
`label_id`, or `domain`. Recorder-compatible views include `states_meta`, `statistics_meta`, `state_history`,
and `long_term_statistics` (hourly).

</details>

## Upgrading

The current code requires **Home Assistant 2026.12.3 or later**. It removes `get_automation`, `get_camera_image`,
and the `repairs`, `persistent_notifications`, and `config_entries` sandbox globals.

Use **Device control** for current states and direct control. Administrators can inspect automations through
the **Home Assistant** API. Do not enable that API on an agent used by voice satellites without a signed-in user.
There is no built-in replacement for `get_camera_image`.

## Development

See [Contributing](CONTRIBUTING.md) for setup and [the issue tracker](https://github.com/bradsjm/hacs-llm-sandbox/issues)
to report a problem.

<details>
<summary><b>Why a sandbox?</b></summary>

I built this experiment to see whether a model could use its knowledge of Home Assistant and Python to answer
new questions without a separate tool for each one. I use it with my
[local voice assistant](https://www.home-assistant.io/voice_control/).

For general access from coding agents such as Claude or Codex, see
[ha-mcp](https://github.com/homeassistant-ai/ha-mcp) or the [OpenCode add-on](https://github.com/magnusoverli/opencode).

</details>

<details>
<summary><b>Preview the documentation</b></summary>

GitHub Pages publishes the [documentation](https://bradsjm.github.io/hacs-llm-sandbox/) from
[`docs-site/docs/`](docs-site/docs/). Build the site before changing navigation, Docusaurus configuration,
or pages that describe runtime behavior.

```bash
cd docs-site
pnpm install
pnpm build
pnpm serve
```

</details>

<details>
<summary><b>Run evaluations and interpret reports</b></summary>

The development-only [evaluation harness](llm_sandbox_evals/README.md) tests the sandbox in isolation.
It does not run or benchmark built-in Assist. Interpret results only for requests that need sandbox tools.

The [cases](llm_sandbox_evals/data/cases.yaml) cover direct requests, discovery, service data, conditions,
ambiguity, combined actions, tool contracts, and read answers. The harness checks effects, tool calls, or answers. Canonical
requests determine the leaderboard. Reports show paraphrases and task robustness separately.

Each run creates `eval_data/runs/<run_id>/manifest.json` before any model call. Completed scoring-v9 runs write
`report.json` and `report.html`. The harness rejects v8 and earlier artifacts. Cancelled or failed runs write a
`partial.json` journal. You cannot resume a partial run or render its journal as HTML.

Reports include provider model IDs, reasoning variants, quality (`correct/scored`), coverage (`scored/total`),
Wilson 95% intervals, category results, and causes of operational failures. Interactive runs show a summary on
standard error. Redirect output or add `--machine` for deterministic key-value output.

To regenerate a completed report without model calls, set `RUN_ID` to its directory name under `eval_data/runs/`:

```bash
uv run --group dev --group evals python -m llm_sandbox_evals report "$RUN_ID" --html
uv run --group dev --group evals python -m llm_sandbox_evals report "$RUN_ID" --markdown
```

The [optional code judge](llm_sandbox_evals/README.md#optional-code-quality-judge) requires both `judge_code: true`
on the case and `--judge-model MODEL` on the run. It checks how the model used Python, including the scope of
reads, local computation, round trips, and output size. It cannot change scores, ranking, coverage, or verdicts.
The evaluation guide lists the selected cases, model ID rules, evidence limits, and report fields.

```bash
uv run --group dev --group evals python -m llm_sandbox_evals eval \
  --models gpt-4o-mini --judge-model gpt-5.4
```

During a run, **Activity** shows the phase, from `queued` through `judging` for selected cases. Narrow terminals
keep **Activity** and hide **Variant**. The final **Code judge · advisory** panel summarizes results and flags
cases for review. Full reasons appear in HTML, Markdown, and `report.json`. Machine output omits judge details.

</details>

## Support

[Documentation](https://bradsjm.github.io/hacs-llm-sandbox/) · [Source](https://github.com/bradsjm/hacs-llm-sandbox) · [Report an issue](https://github.com/bradsjm/hacs-llm-sandbox/issues) · [Changelog](CHANGELOG.md) · [Apache 2.0 license](LICENSE)

### Acknowledgements

Thanks to the Home Assistant developers and to Pydantic for [Monty](https://github.com/pydantic/monty).
[OpenAI](https://openai.com/) GPT-5.5 assisted with design and coding through [OpenCode](https://opencode.ai/)
under human supervision.

[Back to top](#assist-agent-sandbox)
