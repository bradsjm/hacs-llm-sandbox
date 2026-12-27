---
title: Troubleshooting
description: Common setup, tool availability, recorder, Energy, and action issues.
---

# Troubleshooting

## The model never calls the tools

Confirm the `Assist Agent Sandbox` tool set is enabled in your conversation agent settings. Installing the integration is not enough.

## Recorder tools are missing

`get_history` and `get_statistics` require Recorder. `get_logbook` requires Recorder and Logbook. `get_energy` requires Recorder and a configured Energy dashboard.

## A visible entity is missing

Check the integration visibility settings and Home Assistant Assist exposure. Hidden entities, config-category entities, and many diagnostic entities are filtered by default.

## Service calls are blocked

Check whether actions are enabled, whether the domain is allowed, and whether the target entity is visible. Policy blocks are reported as action errors rather than Python crashes.

## Code errors repeat

Use a stronger model or a more explicit prompt. The executor includes normalization and guidance, but the model still has to choose the right follow-up.
