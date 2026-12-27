# Depends on: __future__, json, typing, urllib.request.
# Provides: Interactive zero-dependency terminal chat client (`run_chat_client`) connecting to `loom serve` with live SSE streaming and Cartridge Bay slash commands (`/status`, `/carts`, `/mount`, `/auto`, `/clear`).
"""Interactive zero-dependency terminal chat client for `loom serve`."""

from __future__ import annotations

import json
from typing import Any
import urllib.request


def run_chat_client(base_url: str = "http://127.0.0.1:8790", *, max_tokens: int = 512) -> None:
    """Interactive terminal chat client with live Cartridge Bay slash controls."""
    url = base_url.rstrip("/")
    messages: list[dict[str, str]] = []
    print(f"Connected to Loom at {url}. Commands: /status /carts /mount <d...> /auto on|off /clear /quit")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/clear":
            messages.clear()
            print("[cleared history]")
            continue
        if line == "/status":
            print(json.dumps(json.loads(urllib.request.urlopen(f"{url}/v1/loom/status").read()), indent=2))
            continue
        if line == "/carts":
            data = json.loads(urllib.request.urlopen(f"{url}/v1/loom/cartridges").read())
            for c in data["cartridges"]:
                mark = "*" if c["active"] else " "
                compat = c.get("host_compatibility")
                tag = f" [{compat}]" if compat and compat != "full" else ""
                print(f"  [{mark}] {c['domain_id']:24s} ({c['discovery_mechanism']}, {c['n_distinctive_experts']} uniq){tag}")
            continue
        if line.startswith("/mount"):
            doms = line.split()[1:]
            req = urllib.request.Request(
                f"{url}/v1/loom/mount",
                data=json.dumps({"domains": doms}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            print(json.loads(urllib.request.urlopen(req).read()))
            continue
        if line.startswith("/auto"):
            parts = line.split()
            en = len(parts) < 2 or parts[1].lower() in ("on", "true", "1")
            req = urllib.request.Request(
                f"{url}/v1/loom/autopage",
                data=json.dumps({"enabled": en}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            print(json.loads(urllib.request.urlopen(req).read()))
            continue

        text = line.replace("\\n", "\n")
        messages.append({"role": "user", "content": text})
        payload = json.dumps({
            "model": "loom",
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
        }).encode()
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        acc: list[str] = []
        last_loom: dict[str, Any] = {}
        print("loom> ", end="", flush=True)
        with urllib.request.urlopen(req) as resp:
            for raw_line in resp:
                s = raw_line.decode("utf-8").strip()
                if not s.startswith("data: "):
                    continue
                body = s[6:]
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                delta = chunk["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    acc.append(delta)
                    print(delta, end="", flush=True)
                if "loom" in chunk:
                    last_loom = chunk["loom"]
        print()
        if last_loom:
            ev_s = f" | swaps={len(last_loom.get('page_events', []))}" if last_loom.get("page_events") else ""
            nv = last_loom.get("nvme_compiled")
            nv_s = f" | nvme=+{nv['n_experts']}E mass={nv.get('base_mass', 0):.0%}->{nv['kept_mass']:.0%}" if nv else ""
            print(f"  [bay={last_loom.get('active_cartridges', [])}{ev_s}{nv_s} | {last_loom.get('decode_tok_s', 0):.1f} tok/s]")
        messages.append({"role": "assistant", "content": "".join(acc)})
