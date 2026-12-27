---
title: Enable In Assist
description: The required conversation-agent step after installation.
---

# Enable In Assist

After installing the integration, open the settings for the conversation agent you use with Assist and enable the `Assist Agent Sandbox` tool set.

If the tools are not enabled in the agent, the model cannot call `execute_home_code`, `get_history`, `get_statistics`, `get_energy`, or `get_logbook`.

## What should be enabled

Enable the tool set exposed by the integration entry. Tool availability is built by [`LlmSandboxAPI._build_tools`](https://github.com/bradsjm/hacs-llm-sandbox/blob/main/custom_components/llm_sandbox/llm_api/api.py):

- `execute_home_code` is always registered for a loaded entry.
- `get_history` and `get_statistics` are added when recorder support is available.
- `get_energy` is added when recorder is available and the Energy dashboard is configured. Calls return a structured error if none of its sources are visible in the fresh snapshot.
- `get_logbook` is added when Recorder and Logbook support are available.

## Quick verification

Ask Assist a question that clearly needs the tools, such as:

```text
Which lights are on now and have switched on more than twice in the last hour?
```

If your agent UI shows tool calls, you should see the model call the sandbox tool set.
