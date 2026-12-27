# Pre-release history

- Built the `llm_sandbox` Home Assistant custom integration (**Assist Agent Sandbox**) with config and options flows, entry-scoped Assist LLM API registration, visibility filters, prompt profiles, and validation scripts.
- Added bounded Monty Python execution (`execute_home_code`) against fresh, visibility-filtered snapshots with read-only state, registry, service-catalog, and in-memory SQL (`hass.query`) facades.
- Added Recorder-backed analytics tools and facades for `get_history`, `get_statistics`, `get_logbook`, and `get_energy`.
- Replaced the early propose-only `proposed_actions` prototype with opt-in live `hass.services.async_call` execution (disabled by default), validated against the fresh snapshot, allowed domains, visible targets, and per-request call limits.
- Required Home Assistant 2026.12.3 or later and removed `get_automation`, `get_camera_image`, and the `repairs`, `persistent_notifications`, and `config_entries` sandbox globals.
