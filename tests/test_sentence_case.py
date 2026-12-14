"""Figure text in sentence case for the papers (``plots.sentence_case``)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neowise import plots as P


def test_text_rules():
    f = P.sentence_case_text
    assert f("track score") == "Track score"
    assert f("found: main belt, confirmed (12)") == "Found: main belt, confirmed (12)"
    assert f("|galactic latitude| of the field") == "|Galactic latitude| of the field"
    for t in ("x (AU)", "z < 5", "ΔDec (arcsec)", "dβ / dt", "km", "2000 WF179", "$H$ mag", "W3 magnitude", ""):
        assert f(t) == t


def test_a_figure():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="catalogued (3)")
    ax.set_xlabel("track score"), ax.set_ylabel("y (AU)"), ax.legend()
    ax.set_yticks([0, 1], ["confirmed", "likely"])
    ax.text(0.5, 0.5, "main belt")
    assert P.sentence_case(fig) >= 3  # tick labels change when drawn
    assert ax.get_xlabel() == "Track score" and ax.get_ylabel() == "y (AU)"
    assert ax.get_legend().get_texts()[0].get_text() == "Catalogued (3)" and ax.texts[0].get_text() == "Main belt"
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Confirmed", "Likely"]
    plt.close(fig)
