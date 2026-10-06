"""Answer HTML drops scripts, images, and links that are not GitHub."""

from app.api.html import render_answer


def test_script_image_and_foreign_link_are_harmless() -> None:
    html = render_answer(
        "See <script>alert(1)</script> and ![x](https://evil.test/a.png) "
        "and [foreign](https://evil.test/phish) "
        "and [source](https://github.com/acme/app)."
    )
    assert "<script" not in html.lower()
    assert "<img" not in html.lower()
    assert "https://evil.test" not in html
    assert 'href="https://github.com/acme/app"' in html
    assert "foreign" in html
    assert "source" in html
