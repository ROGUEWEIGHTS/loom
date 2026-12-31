# Depends on: __future__, argparse, json, pathlib, typing, loom.native.{registry_schema,registry_store,rkey}, loom.scry_moe.organ_index.
# Provides: Unified `loom catalog` CLI (`list`, `search`, `packs`, `lineage`, `donors`, `compat`, `pull`) and interactive REPL `/catalog`, `/pull`, `/compat`, `/lineage` slash commands for on-the-fly native plug-in discovery, pulling, and pre-flight scry compatibility verification.
"""CLI (`loom catalog`) and REPL slash commands for Loom's per-Core-ABI registry, lineage, and compat."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from loom.native.registry_schema import (
    DEFAULT_CORE_ABI,
    format_lineage_tree,
    read_cartridge_card,
    resolve_core_abi,
    search_registry,
)
from loom.native.registry_store import (
    default_donor_atlas_path,
    discover_installed_registry,
    load_local_registry_index,
    pull_registry_index,
    pull_registry_item,
    pull_registry_pack,
    resolve_rkeys_for_paths,
)
from loom.native.rkey import check_native_stack_compatibility, format_compat_report


def _load_or_sync_index(args: argparse.Namespace) -> dict[str, Any]:
    abi = resolve_core_abi(getattr(args, "abi", None))
    loom_dir = getattr(args, "models_dir", None)
    reg_src = getattr(args, "registry", None)
    if getattr(args, "sync", False) or reg_src is not None:
        idx, _ = pull_registry_index(abi, registry=reg_src, loom_dir=loom_dir)
        return idx
    idx = load_local_registry_index(abi, loom_dir=loom_dir)
    if idx is None:
        raise FileNotFoundError(
            f"No local registry index for ABI '{abi}'. Run `loom catalog sync --abi {abi}` or pass `--registry <repo_or_dir>`."
        )
    return idx


def _cmd_catalog_list(args: argparse.Namespace) -> None:
    idx = _load_or_sync_index(args)
    rows = search_registry(idx, getattr(args, "query", ""), organ=args.organ, species=args.species, donor=args.donor)
    if args.json:
        print(json.dumps({"core_abi": idx["core_abi"], "count": len(rows), "items": rows}, indent=2))
        return
    print(f"Loom Registry [{idx['core_abi']}] ({len(rows)} plug-ins)")
    for r in rows:
        kb = round(float(r.get("disk_bytes", 0)) / 1024.0, 1)
        donor = ((r.get("lineage") or {}).get("hop1_donor") or {}).get("model_id") or "-"
        tag_s = f"{r.get('organ')}/{r.get('species')}"
        print(f"  {r['id']:<24} | {tag_s:<18} | {kb:7.1f} KiB | donor={donor:<22} | {r.get('description', '')[:58]}")


def _cmd_catalog_packs(args: argparse.Namespace) -> None:
    idx = _load_or_sync_index(args)
    packs = idx.get("packs") or {}
    if args.json:
        print(json.dumps({"core_abi": idx["core_abi"], "packs": packs}, indent=2))
        return
    print(f"Curated 4-Organ Packs [{idx['core_abi']}] ({len(packs)} packs)")
    for pid, p in sorted(packs.items()):
        drv = (p.get("driver") or {}).get("id") if isinstance(p.get("driver"), Mapping) else None
        ma = [e["id"] if isinstance(e, Mapping) else str(e) for e in p.get("memory_a", ())]
        mb = list(p.get("memory_b") or ())
        si = list(p.get("silicon") or ())
        print(f"  {pid:<18} | driver={drv or '-':<8} | carts={len(ma)} | facts={len(mb)} | silicon={','.join(si) or '-'}")
        print(f"    {p.get('description', '')}")


def _cmd_catalog_lineage(args: argparse.Namespace) -> None:
    p = Path(args.target).expanduser()
    if p.is_file():
        sc = p.with_suffix(".json") if p.suffix == ".safetensors" else p
        card = read_cartridge_card(sc)
        if card is None:
            raise ValueError(f"Sidecar {sc} does not contain a Cartridge Card v2 (`card` block)")
    else:
        idx = _load_or_sync_index(args)
        if args.target not in idx["items"]:
            raise KeyError(f"Item {args.target!r} not in {idx['core_abi']} registry")
        card = idx["items"][args.target]
    print(json.dumps(card, indent=2) if args.json else format_lineage_tree(card))


def _cmd_catalog_donors(args: argparse.Namespace) -> None:
    from loom.scry_moe.organ_index import search_organ_index

    atlas_p = Path(args.atlas).expanduser() if args.atlas else default_donor_atlas_path(loom_dir=args.models_dir)
    if not atlas_p.is_file():
        raise FileNotFoundError(f"Donor atlas index not found at {atlas_p}; pass --atlas <donor_organ_index.json>.")
    idx = json.loads(atlas_p.read_text(encoding="utf-8"))
    if args.query:
        rows = search_organ_index(idx, args.query, donor=args.donor, top_k=args.top_k)
    else:
        rows = [d for d in idx.get("drawers", []) if (args.donor is None or d.get("donor") == args.donor)][: args.top_k]
    if args.json:
        print(json.dumps({"n_donors": idx.get("n_donors"), "n_drawers": idx.get("n_drawers"), "results": rows}, indent=2))
        return
    print(f"Donor Organ Atlas ({idx.get('n_donors')} donors, {idx.get('n_drawers')} blind zero-data scry drawers)")
    for r in rows:
        toks = ", ".join(r.get("top_wu_tokens", [])[:6])
        lbl = r.get("drawer_label") or "(unlabeled)"
        print(f"  {r['donor']:<18} {r['community_id']:<4} ({r['n_experts']:4d}E {r['layer_span']}) [{r.get('extracted_status', 'unextracted'):<14}] {lbl} | {toks}")


def _cmd_catalog_compat(args: argparse.Namespace) -> None:
    abi = resolve_core_abi(args.abi)
    reg = discover_installed_registry(abi, loom_dir=args.models_dir)
    targets: dict[str, Path] = {}
    for raw in args.targets:
        p = Path(raw).expanduser()
        if p.is_file():
            targets[p.stem] = p
        elif raw in reg["cartridges"]:
            targets[raw] = reg["cartridges"][raw]
        else:
            raise FileNotFoundError(f"Cartridge {raw!r} not found as path or installed in {abi} registry")
    recs = resolve_rkeys_for_paths(targets, rkey_paths=reg["rkeys"], default_abi=abi)
    rep = check_native_stack_compatibility(recs, expected_abi=abi)
    print(json.dumps(rep, indent=2) if args.json else format_compat_report(rep))


def _cmd_catalog_pull(args: argparse.Namespace) -> None:
    abi = resolve_core_abi(args.abi)
    out_rows = []
    for raw in args.targets:
        tok = str(raw).strip()
        if tok.startswith("pack:"):
            res = pull_registry_pack(tok.removeprefix("pack:"), core_abi=abi, registry=args.registry, loom_dir=args.models_dir, verify_sha=not args.no_verify)
        else:
            iid = tok.split(":", 1)[1] if ":" in tok else tok
            res = pull_registry_item(iid, core_abi=abi, registry=args.registry, loom_dir=args.models_dir, verify_sha=not args.no_verify)
        out_rows.append(res)
    if args.json:
        print(json.dumps(out_rows if len(out_rows) > 1 else out_rows[0], indent=2))
    else:
        for r in out_rows:
            if "pack_id" in r:
                print(f"[OK] Pulled pack:{r['pack_id']} ({r['n_files']} files, items={r['items_pulled']}) -> {r['registry_dir']}")
            else:
                print(f"[OK] Pulled {r['id']} [{r['organ']}/{r['species']}] ({len(r['files'])} files) -> {r['registry_dir']}")


def add_catalog_subcommand(sub: Any) -> None:
    """Register `loom catalog {list,search,packs,lineage,donors,compat,pull,sync}` on root CLI."""
    p = sub.add_parser("catalog", help="Search per-Core-ABI plug-in registry, 4-organ packs, donor atlas, lineage & compat")
    csub = p.add_subparsers(dest="catalog_cmd", required=True)

    def _add_reg_opts(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--abi", default=DEFAULT_CORE_ABI, help="Core ABI or alias (v1.6, v1.5, loom-v1.6-asymrad-d1536)")
        sp.add_argument("--registry", default=None, help="Override registry HF repo ID or local mirror directory")
        sp.add_argument("--models-dir", type=Path, default=None, help="LOOM_HOME directory (default: ~/.cache/loom)")
        sp.add_argument("--sync", action="store_true", help="Sync registry.json from remote/mirror first")
        sp.add_argument("--json", action="store_true")

    pl = csub.add_parser("list", help="List plug-ins in the Core ABI registry")
    _add_reg_opts(pl)
    pl.add_argument("--organ", default=None); pl.add_argument("--species", default=None); pl.add_argument("--donor", default=None)
    pl.set_defaults(func=_cmd_catalog_list, query="")

    ps = csub.add_parser("search", help="Search plug-ins by keyword, organ, species, or donor")
    ps.add_argument("query", nargs="?", default="")
    _add_reg_opts(ps)
    ps.add_argument("--organ", default=None); ps.add_argument("--species", default=None); ps.add_argument("--donor", default=None)
    ps.set_defaults(func=_cmd_catalog_list)

    pp = csub.add_parser("packs", help="List curated 4-Organ Super-Expert Packs")
    _add_reg_opts(pp)
    pp.set_defaults(func=_cmd_catalog_packs)

    plin = csub.add_parser("lineage", help="Inspect 4-hop cryptographic lineage & C1-C4 completeness of a cartridge")
    plin.add_argument("target", help="Cartridge ID in registry or local .safetensors/.json path")
    _add_reg_opts(plin)
    plin.set_defaults(func=_cmd_catalog_lineage)

    pd = csub.add_parser("donors", help="Search the zero-data multi-donor scry Organ Atlas")
    pd.add_argument("query", nargs="?", default="")
    pd.add_argument("--donor", default=None); pd.add_argument("--atlas", type=Path, default=None)
    pd.add_argument("--models-dir", type=Path, default=None); pd.add_argument("--top-k", type=int, default=15)
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(func=_cmd_catalog_donors)

    pc = csub.add_parser("compat", help="Run <10ms zero-weight-load scry compatibility audit on 2+ native cartridges")
    pc.add_argument("targets", nargs="+", help="Cartridge IDs or .safetensors paths")
    pc.add_argument("--abi", default=DEFAULT_CORE_ABI); pc.add_argument("--models-dir", type=Path, default=None); pc.add_argument("--json", action="store_true")
    pc.set_defaults(func=_cmd_catalog_compat)

    ppu = csub.add_parser("pull", help="Pull plug-in(s) or pack:<name> from the Core ABI registry (SHA-256 verified)")
    ppu.add_argument("targets", nargs="+", help="Item IDs (e.g. pharma_biomed_v1) or pack:<name> (e.g. pack:systems-engineer)")
    _add_reg_opts(ppu)
    ppu.add_argument("--no-verify", action="store_true")
    ppu.set_defaults(func=_cmd_catalog_pull)

    psy = csub.add_parser("sync", help="Sync registry.json for a Core ABI")
    _add_reg_opts(psy)
    psy.set_defaults(func=lambda a: (pull_registry_index(resolve_core_abi(a.abi), registry=a.registry, loom_dir=a.models_dir), print(f"[OK] Synced registry for {resolve_core_abi(a.abi)}")))


def handle_registry_slash_command(
    line: str,
    model: Any,
    avail: dict[str, Path],
    mount_fn: Callable[[str, Path], Any],
    *,
    core_abi: str = DEFAULT_CORE_ABI,
    loom_dir: Path | None = None,
    registry: str | Path | None = None,
) -> bool:
    """Handle live `/catalog`, `/pull`, `/compat`, and `/lineage` REPL commands in `loom native chat`."""
    try:
        if line == "/compat":
            mounted = {nm: avail[nm] for nm in model.list_cartridges() if nm in avail}
            if not mounted:
                print("No mounted cartridges with known paths to check.")
                return True
            reg = discover_installed_registry(core_abi, loom_dir=loom_dir)
            recs = resolve_rkeys_for_paths(mounted, rkey_paths=reg["rkeys"], default_abi=core_abi)
            print(format_compat_report(check_native_stack_compatibility(recs, expected_abi=core_abi)))
            return True
        if line.startswith("/lineage "):
            target = line.split(None, 1)[1].strip()
            fp = avail.get(target)
            card = read_cartridge_card(fp.with_suffix(".json")) if (fp and fp.with_suffix(".json").is_file()) else None
            if card is None:
                idx = load_local_registry_index(core_abi, loom_dir=loom_dir)
                card = (idx or {}).get("items", {}).get(target)
            print(format_lineage_tree(card) if card else f"No Cartridge Card v2 lineage recorded for '{target}'.")
            return True
        if line == "/catalog" or line.startswith("/catalog "):
            q = line.split(None, 1)[1].strip() if " " in line else ""
            idx = load_local_registry_index(core_abi, loom_dir=loom_dir)
            if idx is None:
                print(f"No local registry synced for {core_abi}. Available bundle carts: {sorted(avail)}")
                return True
            rows = search_registry(idx, q)
            for r in rows[:20]:
                print(f"  {r['id']:<24} [{r['organ']}/{r['species']}]  {r.get('description', '')[:60]}")
            return True
        if line.startswith("/pull "):
            tok = line.split(None, 1)[1].strip()
            if tok.startswith("pack:"):
                res = pull_registry_pack(tok.removeprefix("pack:"), core_abi=core_abi, registry=registry, loom_dir=loom_dir)
                reg = discover_installed_registry(core_abi, loom_dir=loom_dir)
                avail.update(reg["cartridges"])
                print(f"Pulled pack:{res['pack_id']} ({res['n_files']} files). Use `/pack {res['pack_id']}` to activate.")
            else:
                iid = tok.split(":", 1)[1] if ":" in tok else tok
                res = pull_registry_item(iid, core_abi=core_abi, registry=registry, loom_dir=loom_dir)
                reg = discover_installed_registry(core_abi, loom_dir=loom_dir)
                avail.update(reg["cartridges"])
                if iid in avail:
                    mount_fn(iid, avail[iid])
                    print(f"Pulled & mounted +{iid} ({core_abi})")
                else:
                    print(f"Pulled {iid} [{res['organ']}/{res['species']}] -> {res['registry_dir']}")
            return True
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[error] {exc}")
        return True
    return False
