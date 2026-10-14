"""Build the API-backed screen from the designer's standalone MELI template.

The design is the source of truth for fonts, the shell and shared components.
Always start from it so rebuilding cannot accumulate CSS or demo handlers.
"""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
HTML = ROOT / "MELIStroke.html"
TEMPLATE = ROOT.parent / "assets" / "MELIStroke_Standalone.html"


def build_html(template: str, main_html: str, css: str, javascript: str) -> str:
    """Keep the designer shell; replace the prototype's content and calculation."""
    main_pattern = re.compile(r"<main\b[^>]*>.*?</main>", re.DOTALL)
    if len(main_pattern.findall(template)) != 1:
        raise ValueError("The design template must contain exactly one main element")
    html = main_pattern.sub(lambda _: main_html.strip(), template, count=1)

    # The anonymous script immediately after main calculates invented demo risks.
    demo_pattern = re.compile(r"(</main>\s*)<script>.*?</script>", re.DOTALL)
    if len(demo_pattern.findall(html)) != 1:
        raise ValueError("Cannot identify the prototype calculation script")
    html = demo_pattern.sub(
        lambda match: match[1] + '<script id="stroke-integration">\n' + javascript + "</script>",
        html,
        count=1,
    )

    # Demo charts/clinical explanations describe fabricated six-point histories.
    # Navigation, account controls and upload feedback stay exactly as designed.
    for source in ("assets/melicare-charts.js", "assets/melicare-clinical-rows.js"):
        html = re.sub(
            r'<script data-source="' + re.escape(source) + r'">.*?</script>',
            "",
            html,
            flags=re.DOTALL,
        )
    # All approved fonts are embedded in the template; avoid redundant web fonts.
    html = re.sub(r"@import url\('https://fonts\.googleapis\.com/[^']*'\);", "", html)
    return html.replace(
        "</head>", '<style id="stroke-integration-v2">\n' + css + "</style>\n</head>", 1
    )


def main() -> None:
    HTML.write_text(
        build_html(
            TEMPLATE.read_text(encoding="utf-8"),
            (ROOT / "stroke_main.html").read_text(encoding="utf-8"),
            (ROOT / "stroke_integration.css").read_text(encoding="utf-8"),
            (ROOT / "stroke_integration.js").read_text(encoding="utf-8"),
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
