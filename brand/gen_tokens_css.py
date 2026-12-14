#!/usr/bin/env python3
"""Generate brand/tokens.css from brand/tokens.json.

Run after editing tokens.json:  python3 brand/gen_tokens_css.py
The first theme in tokens.json (dark) is the default; later themes apply via
[data-theme="<id>"], and "light" also via prefers-color-scheme.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def css_value(v):
    m = re.fullmatch(r"\{(.+)\}", v)
    return f"var(--{m.group(1)})" if m else v


def length(v):
    return f"{v}px" if isinstance(v, (int, float)) and v != 0 else str(v)


def main():
    t = json.loads((HERE / "tokens.json").read_text())
    themes = [th["id"] for th in t["color"]["themes"]]
    first = themes[0]

    def theme_block(theme):
        # First theme: every token. Later themes: only tokens whose value differs.
        lines = []
        for tok in t["color"]["tokens"]:
            val = tok["value"] if isinstance(tok["value"], dict) else {first: tok["value"]}
            v = val.get(theme, val[first])
            if theme == first or v != val[first]:
                lines.append(f"  --{tok['name']}: {css_value(v)};")
        return "\n".join(lines)

    out = ["/* Boxon — generated from tokens.json by gen_tokens_css.py. Do not edit by hand. */"]
    out.append(f':root, [data-theme="{first}"] {{\n  color-scheme: {first};\n{theme_block(first)}\n}}')
    for th in themes[1:]:
        block = theme_block(th)
        out.append(f'[data-theme="{th}"] {{\n  color-scheme: {th};\n{block}\n}}')
        if th == "light":
            indented = block.replace("\n  ", "\n    ")
            out.append(
                "@media (prefers-color-scheme: light) {\n"
                f'  :root:not([data-theme]) {{\n    color-scheme: light;\n  {indented}\n  }}\n}}'
            )

    root = []
    for fam in ("spacing", "radius", "size", "shell", "overlay"):
        for tok in t.get(fam, {}).get("tokens", []):
            root.append(f"  --{tok['name']}: {length(tok['value'])};")
    for key, stack in t["type"]["families"].items():
        root.append(f"  --font-{key}: {stack};")
    out.append(":root {\n" + "\n".join(root) + "\n}")

    for group in t["type"]["groups"]:
        for st in group["styles"]:
            fam = st.get("family", group["family"])
            props = [f"font-family: var(--font-{fam})", f"font-size: {length(st['fontSize'])}"]
            if "lineHeight" in st:
                props.append(f"line-height: {st['lineHeight']}")
            if "fontWeight" in st:
                props.append(f"font-weight: {st['fontWeight']}")
            if "letterSpacing" in st:
                props.append(f"letter-spacing: {st['letterSpacing']}")
            out.append(f".{st['name']} {{ " + "; ".join(props) + "; }")

    (HERE / "tokens.css").write_text("\n\n".join(out) + "\n")
    print("wrote", HERE / "tokens.css")


if __name__ == "__main__":
    main()
