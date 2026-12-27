"""Check the Home Assistant integration against the locked test environment."""

import json
from pathlib import Path
import tomllib

# Read the runtime contract used by Home Assistant and the project used by CI.
manifest = json.loads(Path("custom_components/llm_sandbox/manifest.json").read_text())
# Use the project name to distinguish this integration from locked dependencies.
project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
# Require exactly one matching root package.
(root,) = (pkg for pkg in tomllib.loads(Path("uv.lock").read_text())["package"] if pkg["name"] == project["name"])

# Reject mismatched versions before installing anything.
if not manifest["version"] == project["version"] == root["version"]:
    raise SystemExit("Version mismatch between manifest.json, pyproject.toml and uv.lock.")

# Release Please starts at zero until the first release PR updates its manifest.
released = json.loads(Path(".release-please-manifest.json").read_text())["."]
# Reject a tag that disagrees with the version Home Assistant will install.
if released not in ("0.0.0", manifest["version"]):
    raise SystemExit("Release Please and Home Assistant versions differ.")

# Home Assistant installs the manifest requirements, not the development dependencies.
if sorted(manifest["requirements"]) != sorted(project["dependencies"]):
    raise SystemExit("Runtime requirements differ between manifest.json and pyproject.toml.")
