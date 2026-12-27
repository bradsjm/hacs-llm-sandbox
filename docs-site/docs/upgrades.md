---
title: Upgrades
description: How to approach updates while the integration is early preview software.
---

# Upgrades

Assist Agent Sandbox is experimental preview software. Treat upgrades like any other Home Assistant custom integration update.

## Before upgrading

The integration requires **Home Assistant 2026.12.3 or later** and no longer includes `get_automation`, `get_camera_image`, and the `repairs`, `persistent_notifications`, and `config_entries` sandbox globals. Use **Device control** for current states and direct control. The **Home Assistant** API can inspect automations for administrators. Do not enable that API on an agent used by voice satellites without a signed-in user. There is no built-in replacement for `get_camera_image`.

- Read [`CHANGELOG.md`](https://github.com/bradsjm/hacs-llm-sandbox/blob/main/CHANGELOG.md).
- Review changes to action behavior before using actions.
- Keep a note of your current visibility, action, execution-limit, and prompt settings.

## After upgrading

- Restart Home Assistant if HACS or Home Assistant requires it.
- Confirm the integration loads.
- Confirm the tool set is still enabled in your conversation agent.
- Run a read-only quickstart prompt before trying service actions.
