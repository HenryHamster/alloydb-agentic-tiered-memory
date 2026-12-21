#!/usr/bin/env python3
"""Connect a Hermes Agent home to the memory service.

    python3 scripts/connect-hermes.py --url http://<server>:8765 --token <token> \
        [--memory my-memory] [--hermes-home ~/.hermes]
    python3 scripts/connect-hermes.py --hermes-home ~/.hermes --off

It attaches to the named memory (creating it if nobody used that name before; default: your
login name), copies the `tiered_memory` provider into $HERMES_HOME/plugins/, sets
`memory.provider: tiered_memory` and the service URL and memory name in config.yaml (a backup
is kept next to it), and puts MEMORY_SERVICE_TOKEN in $HERMES_HOME/.env. Restart Hermes
afterwards. Name the same memory as your Claude Code projects to share one memory.

Needs PyYAML (Hermes' own Python has it).
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PLUGIN = REPO / "clients" / "hermes" / "tiered_memory"


def call(url: str, token: str, method: str, path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        url + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        sys.exit(
            f"{method} {path}: HTTP {error.code} {error.read().decode(errors='replace')[:200]}"
        )


def set_env_line(path: Path, key: str, value: str | None) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [line for line in lines if not line.startswith(f"{key}=")]
    if value is not None:
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o600)


def default_memory_name(login: str) -> str:
    """Login names may hold spaces, capitals or accents; memory names may not."""
    ascii_name = (
        unicodedata.normalize("NFKD", login or "").encode("ascii", "ignore").decode().lower()
    )
    name = re.sub(r"[^a-z0-9._-]+", "-", ascii_name)
    return re.sub(r"^[^a-z0-9]+", "", name).rstrip("-")[:63] or "me"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url")
    parser.add_argument("--token")
    parser.add_argument("--memory")
    parser.add_argument("--hermes-home", default=os.environ.get("HERMES_HOME", "~/.hermes"))
    parser.add_argument(
        "--off", action="store_true", help="switch Hermes back to its built-in memory"
    )
    args = parser.parse_args()

    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML is needed: run this with Hermes' Python, or pip install pyyaml")

    home = Path(args.hermes_home).expanduser()
    config_path = home / "config.yaml"
    if not config_path.exists():
        sys.exit(f"No Hermes config at {config_path}; pass --hermes-home")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    memory_config = config["memory"] = config.get("memory") or {}

    if args.off:
        if memory_config.get("provider") == "tiered_memory":
            memory_config.pop("provider")
        backup = config_path.with_name(f"config.yaml.bak-memory-{time.strftime('%Y%m%dT%H%M%S')}")
        shutil.copy2(config_path, backup)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(
            f"Hermes at {home} uses its built-in memory again (backup: {backup.name}). Restart Hermes."
        )
        return

    if not args.url or not args.token:
        sys.exit("Pass --url and --token (from the server's deploy/local/.env)")
    url = args.url.rstrip("/")
    memory = (args.memory or default_memory_name(getpass.getuser())).strip().lower()
    attached = call(url, args.token, "POST", "/v1/memories", {"name": memory, "client": "hermes"})

    target = home / "plugins" / "tiered_memory"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(PLUGIN, target, ignore=shutil.ignore_patterns("__pycache__"))

    backup = config_path.with_name(f"config.yaml.bak-memory-{time.strftime('%Y%m%dT%H%M%S')}")
    shutil.copy2(config_path, backup)
    memory_config["provider"] = "tiered_memory"
    memory_config["tiered_memory"] = {"url": url, "memory": attached["name"]}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    set_env_line(home / ".env", "MEMORY_SERVICE_TOKEN", args.token)

    verb = "Created" if attached.get("created") else "Attached to"
    print(f'{verb} memory "{attached["name"]}" for Hermes at {home}.')
    print(f"Installed the provider in {target}; config backup: {backup.name}. Restart Hermes.")


if __name__ == "__main__":
    main()
