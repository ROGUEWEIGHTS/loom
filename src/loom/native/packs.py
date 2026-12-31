# Depends on: __future__, re, pathlib, typing.
# Provides: Pure-CPU cartridge family/version deduplication, short-alias resolution (`sql`, `rust`, `bash`, `math`, `science`, `tech`, `chat`, `atlas`), manifest-driven & auto-synthesized named packs (`full`, `dev`, `stem`, `sql`, `chat`, `bare`), initial CLI loadout planning, transactional pack swapping, auto-SQL attachment, and REPL `/pack`/`/packs`/`/mount`/`/unmount` helpers for `loom native`.
"""Pure-CPU cartridge packs, version-aware deduplication, and short-alias resolution for `loom native`."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

_VERSION_RE = re.compile(r"^(?P<base>.+?)_v(?P<ver>\d+)$")

_SHORT_ALIAS_PATTERNS: dict[str, tuple[str, ...]] = {
    "sql": ("sql",),
    "rust": ("rust",),
    "bash": ("bash", "linux", "shell"),
    "linux": ("linux", "bash"),
    "shell": ("bash", "linux", "shell"),
    "math": ("gsm8k", "math"),
    "gsm8k": ("gsm8k", "math"),
    "science": ("science", "arc"),
    "arc": ("arc", "science"),
    "myth": ("myth", "literature"),
    "literature": ("literature", "myth"),
    "tech": ("tech",),
    "atlas": ("atlas",),
}

_DEV_KEYWORDS = ("sql", "rust", "bash", "linux", "tech", "code", "python")
_STEM_KEYWORDS = ("gsm8k", "math", "science", "arc", "atlas")


def parse_cartridge_family(name: str) -> tuple[str, int]:
    """Split a cartridge name into `(family, version)` (e.g. `sql_analyst_v2` -> `('sql_analyst', 2)`)."""
    m = _VERSION_RE.match(str(name).strip())
    if m is None:
        return str(name).strip(), 0
    return m.group("base"), int(m.group("ver"))


def is_chat_cartridge(name: str) -> bool:
    """Return True if `name` is a conversational chat-driver cartridge (`chat`, `chat_*`)."""
    low = str(name).strip().lower()
    return low == "chat" or low.startswith("chat_")


def select_chat_driver(available: Sequence[str]) -> str | None:
    """Pick the single best/latest chat driver cartridge (highest `_v<N>`, preferring abstention over legacy)."""
    chats = [str(n) for n in available if is_chat_cartridge(n)]
    if not chats:
        return None
    return max(chats, key=lambda n: (parse_cartridge_family(n)[1], "abstention" in n.lower(), n))


def select_sql_cartridge(available: Sequence[str]) -> str | None:
    """Pick the highest-version SQL cartridge from `available` (e.g. `sql_analyst_v2` over `sql_analyst_v1`)."""
    sqls = [str(n) for n in available if "sql" in str(n).lower()]
    if not sqls:
        return None
    return max(sqls, key=lambda n: (parse_cartridge_family(n)[1], n))


def latest_by_family(available: Sequence[str]) -> list[str]:
    """Deduplicate `available` to the highest version per skill family and at most one chat driver."""
    best_chat = select_chat_driver(available)
    best_spec: dict[str, tuple[int, str]] = {}
    for raw in available:
        nm = str(raw)
        if is_chat_cartridge(nm):
            continue
        fam, ver = parse_cartridge_family(nm)
        cur = best_spec.get(fam)
        if cur is None or (ver, nm) > cur:
            best_spec[fam] = (ver, nm)
    out = [nm for _, nm in sorted(best_spec.values(), key=lambda t: t[1])]
    if best_chat is not None:
        out.insert(0, best_chat)
    return out


def resolve_cartridge_alias(spec: str, available: Mapping[str, Any]) -> str | None:
    """Resolve an exact name, family stem (`sql_analyst`), or short alias (`sql`, `rust`, `chat`) to a catalog key."""
    key = str(spec).strip()
    if not key:
        return None
    if key in available:
        return key
    low = key.lower()
    for nm in sorted(available):
        if nm.lower() == low:
            return nm
    if low == "chat":
        return select_chat_driver(list(available.keys()))

    latest = latest_by_family(list(available.keys()))
    # Exact family match (e.g. "sql_analyst" -> "sql_analyst_v2")
    fam_hits = [nm for nm in latest if parse_cartridge_family(nm)[0].lower() == low]
    if len(fam_hits) == 1:
        return fam_hits[0]
    # Built-in short aliases (e.g. "sql", "rust", "bash", "math", "science", "tech", "atlas")
    if low in _SHORT_ALIAS_PATTERNS:
        pats = _SHORT_ALIAS_PATTERNS[low]
        hits = [nm for nm in latest if any(p in nm.lower() for p in pats)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return max(hits, key=lambda n: (parse_cartridge_family(n)[1], n))
    # Unambiguous prefix match among latest-version cartridges
    pfx_hits = [nm for nm in latest if nm.lower().startswith(low)]
    if len(pfx_hits) == 1:
        return pfx_hits[0]
    return None


def _normalize_pack_entry(
    raw: Any, avail_set: set[str], available: Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(raw, (list, tuple)):
        items_raw, pins_raw, desc = list(raw), [], ""
    elif isinstance(raw, Mapping):
        items_raw = list(raw.get("cartridges") or ())
        pins_raw = list(raw.get("pinned") or ())
        desc = str(raw.get("description") or "")
    else:
        raise ValueError(f"Unsupported pack definition: {raw!r}")
    carts: list[str] = []
    for item in items_raw:
        nm = resolve_cartridge_alias(str(item), available) if str(item) not in avail_set else str(item)
        if nm is not None and nm in avail_set and nm not in carts:
            carts.append(nm)
    pins: list[str] = []
    for item in pins_raw:
        nm = resolve_cartridge_alias(str(item), available) if str(item) not in avail_set else str(item)
        if nm is not None and nm in carts and nm not in pins:
            pins.append(nm)
    for nm in carts:
        if is_chat_cartridge(nm) and nm not in pins:
            pins.append(nm)
    out = {"cartridges": carts, "pinned": pins, "description": desc}
    if isinstance(raw, Mapping):
        for k_opt in ("memory_b", "silicon", "sensory", "scry_cert"):
            if k_opt in raw and raw[k_opt]:
                out[k_opt] = raw[k_opt]
    return out


def discover_packs(
    available: Mapping[str, Any],
    manifest_packs: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Synthesize conflict-free default packs (`full`, `dev`, `stem`, `sql`, `chat`, `bare`) overlaid by manifest packs."""
    avail_keys = sorted(available.keys())
    avail_set = set(avail_keys)
    latest = latest_by_family(avail_keys)
    chat = select_chat_driver(avail_keys)
    chat_ver = parse_cartridge_family(chat)[1] if chat else 0
    # Legacy tiny micro-cart `tech_explain_v1` is superseded in default packs once `chat_v4+` is present
    active_latest = [n for n in latest if not (chat_ver >= 4 and n == "tech_explain_v1")]
    sql = select_sql_cartridge(avail_keys)
    dev_specs = [n for n in active_latest if not is_chat_cartridge(n) and any(k in n.lower() for k in _DEV_KEYWORDS)]
    stem_specs = [n for n in active_latest if not is_chat_cartridge(n) and any(k in n.lower() for k in _STEM_KEYWORDS)]
    non_atlas = [n for n in active_latest if "atlas" not in n.lower()]

    packs: dict[str, dict[str, Any]] = {
        "full": {
            "cartridges": list(active_latest),
            "pinned": [chat] if chat else [],
            "description": "Complete conflict-free brain (latest chat + atlas + all latest specialists)",
        },
        "bare": {
            "cartridges": [],
            "pinned": [],
            "description": "Raw Core OS with 0 cartridges",
        },
    }
    if len(non_atlas) >= 2 and any("atlas" in n.lower() for n in active_latest):
        packs["launch6"] = {
            "cartridges": list(non_atlas),
            "pinned": [chat] if chat else [],
            "description": "Clean full-epoch specialist stack (latest chat + specialists, without micro-atlas)",
        }
    if chat:
        packs["chat"] = {"cartridges": [chat], "pinned": [chat], "description": "Minimal conversational chat driver"}
    if dev_specs:
        dev_list = ([chat] if chat else []) + dev_specs
        packs["dev"] = {"cartridges": dev_list, "pinned": [chat] if chat else [], "description": "Coding & systems pack (SQL, Rust, Bash, Tech)"}
    if stem_specs:
        stem_list = ([chat] if chat else []) + stem_specs
        packs["stem"] = {"cartridges": stem_list, "pinned": [chat] if chat else [], "description": "Math, Science & multi-domain knowledge pack"}
    if sql:
        packs["sql"] = {"cartridges": [sql], "pinned": [], "description": "Dedicated SQL analyst cartridge"}

    if isinstance(manifest_packs, Mapping):
        for pname, pval in manifest_packs.items():
            key = str(pname).strip().lower()
            if key:
                packs[key] = _normalize_pack_entry(pval, avail_set, available)
    return packs


def plan_initial_loadout(
    available: Mapping[str, Path],
    *,
    pack: str | None = None,
    bare: bool = False,
    mount_all: bool = False,
    explicit_mounts: Sequence[str] = (),
    explicit_pins: Sequence[str] = (),
    chat_mode: bool = False,
    default_full: bool = False,
    has_db: bool = False,
    manifest_packs: Mapping[str, Any] | None = None,
) -> tuple[list[str], list[str], str | None]:
    """Compute `(to_mount_specs, pinned_names, active_pack)` cleanly without duplicate-version collisions."""
    pack_key = str(pack).strip().lower() if pack else None
    if bare and (explicit_mounts or mount_all or (pack_key not in (None, "bare"))):
        raise ValueError("Cannot combine --bare with --pack, --mount, or --mount-all.")
    packs = discover_packs(available, manifest_packs)
    if pack_key is not None and pack_key not in packs:
        raise ValueError(f"Unknown --pack {pack!r} (available: {sorted(packs.keys())})")

    to_mount: list[str] = []
    pinned: list[str] = []
    active_pack: str | None = None

    if bare or pack_key == "bare":
        return [], [], "bare"
    if pack_key is not None:
        entry = packs[pack_key]
        to_mount.extend(entry["cartridges"])
        pinned.extend(entry["pinned"])
        active_pack = pack_key
    elif mount_all:
        to_mount.extend(latest_by_family(list(available.keys())))
        active_pack = "full"
    elif explicit_mounts:
        pass
    elif default_full and available:
        entry = packs["full"]
        to_mount.extend(entry["cartridges"])
        pinned.extend(entry["pinned"])
        active_pack = "full"
    elif chat_mode and available:
        chat = select_chat_driver(list(available.keys()))
        if chat is not None:
            to_mount.append(chat); pinned.append(chat); active_pack = "chat"

    for raw in explicit_mounts:
        res = resolve_cartridge_alias(str(raw), available)
        item = res if res is not None else str(raw)
        if item not in to_mount:
            to_mount.append(item)

    if has_db and not any("sql" in m.lower() for m in to_mount):
        sql = select_sql_cartridge(list(available.keys()))
        if sql is not None:
            to_mount.append(sql)

    if chat_mode:
        present_chats = [m for m in to_mount if is_chat_cartridge(m)]
        if not present_chats and pack_key is None:
            chat = select_chat_driver(list(available.keys()))
            if chat is not None:
                to_mount.insert(0, chat)
                present_chats = [chat]
        for ch in present_chats:
            if ch not in pinned:
                pinned.append(ch)

    for raw_pin in explicit_pins:
        res = resolve_cartridge_alias(str(raw_pin), available)
        item = res if res is not None else str(raw_pin)
        if item not in pinned:
            pinned.append(item)
    return to_mount, pinned, active_pack


def apply_cartridge_pack(
    model: Any,
    available: Mapping[str, Path],
    pack_name: str,
    mount_fn: Callable[[str, Path], Any],
    *,
    manifest_packs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Swap mounted cartridges to `pack_name` cleanly, preserving router pin hygiene."""
    packs = discover_packs(available, manifest_packs)
    key = str(pack_name).strip().lower()
    if key not in packs:
        raise KeyError(f"Unknown pack {pack_name!r} (available: {sorted(packs.keys())})")
    entry = packs[key]
    want = list(entry["cartridges"])
    want_set = set(want)
    for cur in list(model.list_cartridges()):
        if cur not in want_set:
            model.unmount_cartridge(cur)
    router = getattr(model, "_cart_router", None)
    if router is not None and hasattr(router, "pinned"):
        router.pinned = {p for p in router.pinned if p in want_set}
        for p in entry["pinned"]:
            router.pinned.add(p)
    for nm in want:
        if nm not in model.list_cartridges():
            mount_fn(nm, available[nm])
    return {"pack": key, "mounted": model.list_cartridges(), "description": entry["description"]}


def ensure_sql_cartridge_mounted(
    model: Any,
    available: Mapping[str, Path],
    mount_fn: Callable[[str, Path], Any],
) -> str | None:
    """If no SQL cartridge is mounted yet, auto-mount the bundle's latest SQL cartridge."""
    if any("sql" in nm.lower() for nm in model.list_cartridges()):
        return None
    sql = select_sql_cartridge(list(available.keys()))
    if sql is None or sql not in available:
        return None
    mount_fn(sql, available[sql])
    return sql


def handle_pack_slash_command(
    line: str,
    model: Any,
    avail: Mapping[str, Path],
    mount_fn: Callable[[str, Path], Any],
    *,
    manifest_packs: Mapping[str, Any] | None = None,
) -> bool:
    """Handle `/packs`, `/pack <name>`, `/mount <name|alias|all|path>`, and `/unmount <name|all>` in REPL."""
    if line == "/packs":
        for nm, info in sorted(discover_packs(avail, manifest_packs).items()):
            print(f"  {nm:<6} -> {info['cartridges']}  ({info['description']})")
        return True
    if line.startswith("/pack "):
        arg = line.split(None, 1)[1].strip()
        try:
            res = apply_cartridge_pack(model, avail, arg, mount_fn, manifest_packs=manifest_packs)
            print(f"Switched to pack '{res['pack']}': mounted={res['mounted']}")
        except (KeyError, OSError, ValueError, ImportError) as exc:
            print(f"[error] {exc}")
        return True
    if line == "/mount all":
        try:
            res = apply_cartridge_pack(model, avail, "full", mount_fn, manifest_packs=manifest_packs)
            print(f"Mounted all latest skills: {res['mounted']}")
        except (KeyError, OSError, ValueError, ImportError) as exc:
            print(f"[error] {exc}")
        return True
    if line == "/unmount all":
        for nm in list(model.list_cartridges()):
            model.unmount_cartridge(nm)
        print("Unmounted all cartridges (bare Core OS).")
        return True
    if line.startswith("/mount "):
        spec = line.split(None, 1)[1].strip()
        resolved = resolve_cartridge_alias(spec, avail)
        fp = avail.get(resolved) if resolved is not None else (Path(spec).expanduser() if Path(spec).expanduser().is_file() else None)
        if fp is None:
            print(f"Unknown cartridge '{spec}'. Available: {sorted(avail)} | Packs: {sorted(discover_packs(avail, manifest_packs))}")
        else:
            nm = resolved if resolved is not None else fp.stem.removeprefix("cart_").removesuffix("_folded")
            try:
                mount_fn(nm, fp)
                print(f"Mounted +{nm}")
            except (OSError, ValueError, ImportError) as exc:
                print(f"[error] {exc}")
        return True
    if line.startswith("/unmount "):
        spec = line.split(None, 1)[1].strip()
        target = spec if spec in model.list_cartridges() else (resolve_cartridge_alias(spec, {k: True for k in model.list_cartridges()}) or spec)
        print(f"Unmounted: {model.unmount_cartridge(target)}")
        return True
    return False
