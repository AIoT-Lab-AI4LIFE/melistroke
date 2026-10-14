"""Guard the designer shell and prevent prototype risks from reaching the API UI."""

from html.parser import HTMLParser
from pathlib import Path
import re

import pytest

from stroke_inference.ui.build_html import build_html


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def screen():
    template = (ROOT / "assets/MELIStroke_Standalone.html").read_text(encoding="utf-8")
    parts = [(ROOT / "ui" / name).read_text(encoding="utf-8") for name in (
        "stroke_main.html", "stroke_integration.css", "stroke_integration.js"
    )]
    return template, build_html(template, *parts), parts


def test_designer_shell_and_embedded_fonts_are_preserved(screen):
    template, html, _ = screen
    for pattern in (r"<body\b[^>]*>", r"<header\b.*?</header>", r'<nav class="dxNav">.*?</nav>'):
        assert re.search(pattern, html, re.DOTALL)[0] == re.search(pattern, template, re.DOTALL)[0]
    assert re.findall(r"@font-face\s*\{.*?\}", html, re.DOTALL) == re.findall(
        r"@font-face\s*\{.*?\}", template, re.DOTALL
    )
    assert "fonts.googleapis.com" not in html


def test_only_live_inference_replaces_demo_calculations(screen):
    _, html, _ = screen
    assert html.count('<script id="stroke-integration">') == 1
    assert html.count('<style id="stroke-integration-v2">') == 1
    assert "await api('/v1/assessments'" in html
    assert "assets/melicare-charts.js" not in html
    assert "assets/melicare-clinical-rows.js" not in html
    assert 'id="aiRiskValue"' not in html
    assert "mốc dữ liệu minh họa" not in html
    for source in ("melicare-navigation.js", "melicare-uploads.js", "melicare-auth.js"):
        assert f'data-source="assets/{source}"' in html


class ElementIds(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "id":
                self.ids.append(value)


def test_screen_has_unique_ids_and_all_javascript_targets(screen):
    _, html, parts = screen
    parser = ElementIds()
    parser.feed(html)
    assert len(parser.ids) == len(set(parser.ids))
    targets = set(re.findall(r"\$\('([^']+)'\)", parts[2]))
    assert targets <= set(parser.ids)
    assert "notes_vi: notes" in parts[2]
    assert "notes: notes" not in parts[2]


def test_generated_handoff_is_reproducible(screen):
    template, html, parts = screen
    assert html == build_html(template, *parts)
    assert html == (ROOT / "ui/MELIStroke.html").read_text(encoding="utf-8")


def test_invalid_template_fails_instead_of_keeping_fake_risks(screen):
    template, _, parts = screen
    with pytest.raises(ValueError, match="exactly one main"):
        build_html(template.replace("<main>", "<article>"), *parts)
    with pytest.raises(ValueError, match="prototype calculation"):
        build_html(template.replace("</main>\n<script>", "</main>\n<script id=\"unknown\">"), *parts)
