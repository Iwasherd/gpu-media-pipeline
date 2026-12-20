from __future__ import annotations

import re

from media_worker import templates
from media_worker.config import RenderConfig
from media_worker.protocol import Canvas, SceneOverlay

VIDEO = Canvas(1080, 1920)
EVIL = '<script>alert("x")</script><img src=x onerror=alert(1)>&'


def assert_escaped(html: str) -> None:
    assert "<script>" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html


def test_all_user_text_is_escaped_in_every_template():
    overlay = SceneOverlay(template="caption", title=EVIL, lines=(EVIL,))
    assert_escaped(templates.end_card_html(overlay, VIDEO, cta=EVIL, footer=EVIL))
    assert_escaped(templates.text_card_html(overlay, VIDEO, footer=EVIL))
    for template in ("bubbles", "pills", "caption"):
        pages = templates.overlay_layers_html(SceneOverlay(template=template, title=EVIL, lines=(EVIL, EVIL)), VIDEO)
        assert pages
        for page in pages:
            assert_escaped(page)


def test_attribute_values_are_escaped():
    html = templates.image_card_html('file:///tmp/a.png" onload="alert(1)', VIDEO)
    assert 'onload="alert(1)"' not in html
    assert "&quot; onload=&quot;" in html
    assert '<html lang="en">' in templates.page("", VIDEO)


def test_pages_block_scripts_and_network():
    html = templates.page("<p>x</p>", VIDEO)
    assert "default-src 'none'" in html
    assert "script-src" not in html
    assert "width:1080px;height:1920px" in html


def test_bubbles_render_one_layer_per_line_with_stable_layout():
    overlay = SceneOverlay(template="bubbles", title="Title", lines=("one", "two", "three"))
    pages = templates.overlay_layers_html(overlay, VIDEO)
    assert len(pages) == templates.overlay_layer_count(overlay) == 3
    for k, page in enumerate(pages):
        # Every layer lays out all bubbles; only its own is visible.
        assert page.count('class="bubble') == 3
        assert page.count(' hidden">') == 2
        assert ("Title" in page) is (k == 0)


def test_empty_overlays_render_nothing():
    assert templates.overlay_layers_html(None, VIDEO) == []
    assert templates.overlay_layers_html(SceneOverlay(template="none", title="x"), VIDEO) == []
    assert templates.overlay_layers_html(SceneOverlay(template="caption"), VIDEO) == []
    assert templates.overlay_layer_count(SceneOverlay(template="pills", lines=("a", "b"))) == 1


def test_end_card_shows_the_button_and_footer_only_when_configured():
    plain = templates.end_card_html(None, VIDEO)
    assert 'class="btn"' not in plain and 'class="url"' not in plain
    html = templates.end_card_html(None, VIDEO, cta="Start now", footer="example.com")
    assert '<div class="btn">Start now</div>' in html and '<div class="url">example.com</div>' in html


def test_cards_use_a_css_mark_and_no_external_resources():
    overlay = SceneOverlay(template="caption", title="Title", lines=("Line",))
    html = templates.end_card_html(overlay, VIDEO)
    assert html.count('class="mark"') == 1 and "<img" not in html
    assert 'class="tag">Title<' in html and 'class="sub">Line<' in html
    assert "<img" not in templates.text_card_html(overlay, VIDEO)
    assert "@font-face" not in templates.base_css()


def test_unicode_text_is_kept():
    title = "Caf\u00e9 \u0423\u0441\u044f \u0440\u043e\u0431\u043e\u0442\u0430"
    html = templates.text_card_html(SceneOverlay(template="caption", title=title), VIDEO)
    assert title in html


def _css_block(selector: str) -> dict[str, str]:
    css = (templates.TEMPLATE_DIR / "cards.css").read_text(encoding="utf-8")
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css)
    assert match, selector
    decls = (decl.split(":", 1) for decl in match.group(1).split(";") if ":" in decl)
    return {key.strip(): value.strip() for key, value in decls}


def test_image_card_screenshot_is_large_and_survives_the_ken_burns_zoom():
    frame = _css_block(".image-frame")
    top, bottom = float(frame["top"].rstrip("%")), float(frame["bottom"].rstrip("%"))
    side = min(int(frame["left"].removesuffix("px")), int(frame["right"].removesuffix("px")))
    # A phone screenshot gets most of the canvas height.
    assert 100 - top - bottom >= 70
    # The centred zoom crops (1 - 1/zoom) / 2 of every side by its last frame: the frame stays inside.
    crop = (1 - 1 / RenderConfig().ken_burns_zoom) / 2
    assert top >= crop * 100
    assert bottom >= crop * 100
    assert side >= crop * VIDEO.width


def test_caption_stays_above_the_player_controls_zone():
    # Keep the bottom ~20% of a vertical video free for player controls and platform UI.
    assert float(_css_block(".cap")["bottom"].rstrip("%")) >= 20
    for template in ("pills", "caption"):
        page = templates.overlay_layers_html(SceneOverlay(template=template, title="Programs", lines=("one",)), VIDEO)[0]
        assert '<div class="cap">' in page, template
