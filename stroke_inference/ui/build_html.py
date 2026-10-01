"""Embed the Stroke screen assets into the single HTML file for MELI handoff."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
HTML = ROOT / "MELIStroke.html"


def main() -> None:
    html = HTML.read_text(encoding="utf-8")
    main_start = html.index("<main>")
    main_end = html.index("</main>", main_start) + len("</main>")
    html = html[:main_start] + (ROOT / "stroke_main.html").read_text(encoding="utf-8").strip() + html[main_end:]

    script_start = html.index("<script>", main_start)
    script_end = html.index("</script>", script_start) + len("</script>")
    app_script = "<script>\n" + (ROOT / "stroke_integration.js").read_text(encoding="utf-8") + "</script>"
    html = html[:script_start] + app_script + html[script_end:]

    style_start = html.find('<style id="stroke-integration-v1">')
    if style_start >= 0:
        style_end = html.index("</style>", style_start) + len("</style>")
        if html[style_end:style_end + 1] == "\n":
            style_end += 1
        html = html[:style_start] + html[style_end:]
    app_style = '<style id="stroke-integration-v1">\n' + (ROOT / "stroke_integration.css").read_text(encoding="utf-8") + "</style>"
    html = html.replace("</head>", app_style + "\n</head>", 1)
    HTML.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
