#!/usr/bin/env python3
"""Generate crates/boxon-ui/ui/tokens/palette.slint from brand/tokens.json (#405).

tokens.json is the single source of the Boxon design system. gen_tokens_css.py
writes the web stylesheet; this script writes the Slint palette, so the
launcher, Leanback and the in-game Quick Menu use the same values as the site.

Output: one `Palette` global with every colour token as `<name>-<theme>`
(`ground-dark`, `ground-light`, ...) and the overlay compositing numbers.
Semantic mapping (theme and shell selection) stays hand-written in
`surface.slint`, which must not hold hex literals.

Usage:
  python3 brand/gen_tokens_slint.py          # write palette.slint
  python3 brand/gen_tokens_slint.py --check  # exit 1 if palette.slint is stale
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "crates" / "boxon-ui" / "ui" / "tokens" / "palette.slint"
HEX = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


def ident(name: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9-]*", name):
        raise SystemExit(f"token name {name!r} is not a valid Slint identifier")
    return name


def colour(name: str, value: str) -> str:
    if not HEX.match(value):
        raise SystemExit(f"{name}: Slint palette takes hex colours only, got {value!r}")
    return value.lower()


def render(tokens: dict) -> str:
    themes = [t["id"] for t in tokens["color"]["themes"]]
    lines = [
        "// Boxon colour palette, GENERATED from brand/tokens.json by brand/gen_tokens_slint.py (#405).",
        "// Do not edit by hand: change brand/tokens.json and rerun the generator.",
        "// INVARIANT (#339): This is the ONLY .slint file permitted to contain #hex literals.",
        "",
        "export global Palette {",
    ]
    for tok in tokens["color"]["tokens"]:
        name = ident(tok["name"])
        val = tok["value"] if isinstance(tok["value"], dict) else {themes[0]: tok["value"]}
        for th in themes:
            v = colour(name, val.get(th, val[themes[0]]))
            lines.append(f"    out property <color> {name}-{th}: {v};")
    overlay = {t["name"]: t["value"] for t in tokens.get("overlay", {}).get("tokens", [])}
    if overlay:
        lines.append("")
        lines.append("    // In-game Quick Menu compositing (read by the present pass through Surface).")
        for name, value in overlay.items():
            lines.append(f"    out property <float> {ident(name)}: {float(value)};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render(json.loads((HERE / "tokens.json").read_text()))
    if "--check" in sys.argv[1:]:
        if OUT.read_text() != text:
            print(f"{OUT} is stale: run python3 brand/gen_tokens_slint.py", file=sys.stderr)
            return 1
        print("palette.slint matches tokens.json")
        return 0
    OUT.write_text(text)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
