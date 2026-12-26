"""Dashboard bugs found in use, replayed in a real browser: each test failed before its fix."""
import json

import pytest
from playwright.sync_api import expect

from app.config import BASE_DIR
from app.services import router
from app.services.analysis import analyze_prompt

APP = (BASE_DIR.parent / "frontend/app.html").as_uri()


PROMPTS = [
    ("General", "What is the capital of France?"),
    ("General", "How can I improve my English?"),
    ("General", "Explique la photosynthèse en deux phrases."),
    ("General", "Quel jour tombe le 25/12/2026 ?"),
    ("General", "Compute 12 * 7, then 1/2 + 1/3."),
    ("General", "Quel est le prix du pain par rapport à celui du riz ?"),
    ("General", "Pourquoi évaluer la complexité ? Quelle stratégie ? Démontre-le étape par étape."),
    ("General", "Write an article about bees, with a trade-off analysis."),
    ("Coding", "import numpy as np\nprint(np.zeros(3))"),
    ("Coding", "Débogue cette requête : SELECT nom FROM élèves WHERE âge > 12;"),
    ("Coding", "I will return home on Sunday, please select a gift."),
    ("Summarization", "Résume ce rapport."),
    ("Summarization", "Write a detailed summary of this article."),
    ("Summarization", "Voilà l’été à Tunis, déjà très chaud. " * 60),
    ("Translation", "Traduis « À bientôt » en anglais."),
    ("Reasoning", "Quels sont les dix premiers nombres premiers ?"),
    ("Reasoning", "Prove step by step that the square root of 2 is irrational."),
]


def open_app(browser, view, storage=None, api=None, **options):
    """Open a dashboard view with these saved values, in Live mode when an API address is given."""
    values = {key: json.dumps(value) for key, value in (storage or {}).items()}
    if api:
        values |= {"liveMode": "true", "backendUrl": f"{api}/api/v1"}
    page = browser.new_page(**options)
    page.add_init_script(f"""
        for (const [key, value] of Object.entries({json.dumps(values)})) localStorage.setItem('ecoroute:' + key, value);
    """)
    page.goto(f"{APP}#{view}")
    return page


def submit(page, prompt, category="General"):
    page.locator(f'[data-cat="{category}"]').click()
    page.locator("#promptInput").fill(prompt)
    page.locator("#routeBtn").click()


# ---------------------------------------------------------------- Simulation
def test_simulation_analyses_prompts_like_the_backend(browser):
    page = open_app(browser, "router", reduced_motion="reduce")
    for category, prompt in PROMPTS:
        submit(page, prompt, category)
        expect(page.locator("#toGuardian")).to_be_visible()
        shown = page.locator("#routerResult .analysis-strip .v").all_text_contents()
        reply_length = int("".join(filter(str.isdigit, shown[2].split("~")[1])))
        signals = page.locator("#routerResult > p.small").text_content().removeprefix("Signals: ").lower()

        expected = analyze_prompt(prompt, category.lower())
        assert shown[1] == f"{expected['complexity'].title()} · {expected['complexity_score']}/100", prompt
        assert reply_length == expected["expected_tokens"], prompt
        assert signals == " · ".join(expected["signals"]), prompt


def test_clear_cancels_a_running_simulation(browser):
    page = open_app(browser, "router")
    page.clock.install()
    submit(page, "What is the capital of France?")
    expect(page.locator("#routeBtn")).to_be_disabled()
    page.locator("#clearBtn").click()
    expect(page.locator("#routeBtn")).to_be_enabled()
    page.clock.run_for(5000)
    expect(page.locator("#routerResult")).to_be_hidden()
    assert page.evaluate("localStorage.getItem('ecoroute:runs')") is None


def test_a_resize_keeps_unsaved_settings_and_redraws_the_chart(browser):
    page = open_app(browser, "settings", viewport={"width": 1300, "height": 900})
    page.locator("#sPriority").select_option("quality")
    page.set_viewport_size({"width": 1000, "height": 900})
    page.wait_for_timeout(400)
    expect(page.locator("#sPriority")).to_have_value("quality")

    page.goto(f"{APP}#overview")
    page.set_viewport_size({"width": 600, "height": 900})
    page.wait_for_function("""() => {
        const chart = document.querySelector('#ovLine');
        return chart.querySelector('svg').getAttribute('viewBox') === `0 0 ${chart.clientWidth} 260`;
    }""")


def test_router_result_fits_on_a_phone(browser):
    page = open_app(browser, "router", viewport={"width": 390, "height": 844}, reduced_motion="reduce")
    submit(page, "Prove step by step that the square root of 2 is irrational.", "Reasoning")
    expect(page.locator("#toGuardian")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_a_single_tier_fills_the_donut(browser):
    page = open_app(browser, "overview")
    width = page.evaluate("""() => {
        const el = document.querySelector('#ovDonut');
        Charts.donut(el, { items: [{ label: 'Light', value: 3, color: '#000' }, { label: 'Medium', value: 0, color: '#000' }] });
        return el.querySelector('path').getBBox().width;
    }""")
    assert width == pytest.approx(144, abs=1)


def test_increases_over_a_light_baseline_are_shown(browser):
    page = open_app(browser, "overview", {"settings": {"baseline": "Llama 3.1 8B"}})
    assert all(text.startswith("+") for text in page.locator("#ovKpis .delta").all_text_contents()[1:])
    routed_to_baseline = page.locator("#ovTable tbody tr", has_text="Llama 3.1 8B").first
    expect(routed_to_baseline.locator("td").last).to_have_text("0 %")


def test_simulation_names_the_baseline_it_really_uses(browser):
    page = open_app(browser, "overview", {"settings": {"baseline": "A model of the Live catalogue only"}})
    expect(page.locator("#ovBaselineName")).to_have_text("GPT-5 (high)")


def test_saved_runs_show_their_age(browser):
    run = {"when": "just now", "category": "General", "level": "Low", "model": "Llama 3.1 8B", "tier": "light", "C": 0.1, "saving": 0.5}
    page = open_app(browser, "overview", {"runs": [run, {**run, "at": 1_750_000_000_000}, {"model": "incomplete"}]})
    ages = page.locator("#ovTable tbody td:first-child")
    expect(ages.nth(0)).to_contain_text("earlier")
    expect(ages.nth(1)).to_contain_text("Jun 15")
    expect(ages.nth(2)).to_contain_text("3 min ago")          # first demo row: the incomplete entry is ignored


# ---------------------------------------------------------------- Live mode
def test_live_mode_applies_the_browser_settings(browser, live_api):
    page = open_app(browser, "router", {"settings": {"local": "deny", "threshold": 82}}, live_api)
    expect(page.locator("#routerModeBadge")).to_have_text("Live data")
    with page.expect_request("**/route") as sent:
        submit(page, "Translate hello into French.", "Translation")
    body = sent.value.post_data_json
    assert (body["execution_preference"], body["quality_threshold"]) == ("cloud", 0.82)
    expect(page.locator("#routerResult .reco")).to_contain_text("engine cloud")
    page.goto(f"{APP}#guardian")
    expect(page.locator("#gDetails")).to_contain_text("82 / 100")


def test_a_cut_answer_is_announced(browser, live_api):
    page = open_app(browser, "router", api=live_api)
    submit(page, "Tell me about bees. CUTME")
    expect(page.locator("#routerResult .alert")).to_contain_text("this answer is incomplete")
    submit(page, "Tell me about bees.")
    expect(page.locator("#routerResult .answer-box")).to_contain_text("complete and clear")
    expect(page.locator("#routerResult .alert")).to_have_count(0)


def test_a_measurement_replaces_the_estimate(browser, live_api, monkeypatch):
    class Meter:
        enabled = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def result(self):
            return {"energy_wh": 0.0079}

    monkeypatch.setattr(router, "GpuEnergyMeter", Meter)
    page = open_app(browser, "router", api=live_api)
    submit(page, "Translate hello into French.", "Translation")
    expect(page.locator("#routerResult .answer-box")).to_be_visible()
    for place in ("#impactMessage", "#impactSession"):
        expect(page.locator(place)).to_contain_text("≈ 0,0079 Wh")


def test_live_overview_keeps_small_impacts_readable(browser, live_api):
    page = open_app(browser, "router", api=live_api)
    submit(page, "Translate hello into French.", "Translation")
    expect(page.locator("#routerResult .answer-box")).to_be_visible()
    page.goto(f"{APP}#overview")
    expect(page.locator("#ovKpis")).to_contain_text("executed locally")
    expect(page.locator(".sidebar-foot b")).to_have_text("Live mode")
    cards = page.locator("#ovKpis .kpi").all_text_contents()[1:]
    assert not any("0.00" in card or "100 %" in card for card in cards), cards
    ticks = page.locator("#ovLine .axis text[text-anchor=end]").all_text_contents()
    assert len(set(ticks)) == len(ticks) > 2, ticks

    page.goto(f"{APP}#settings")
    page.locator("#resetAll").click()
    expect(page.locator(".sidebar-foot b")).to_have_text("Demo mode")
    page.goto(f"{APP}#router")
    expect(page.locator("#impactSession")).to_be_hidden()


def test_live_donut_includes_unclassified_models(browser, live_api):
    usage = {"tiers": {"light": 1, "medium": 0, "reasoning": 0, "powerful": 0}, "local_share_pct": 100, "unclassified_requests": 3}
    page = open_app(browser, "router", api=live_api)
    page.route("**/analytics/model-usage?*", lambda route: route.fulfill(json=usage, headers={"Access-Control-Allow-Origin": "*"}))
    page.goto(f"{APP}#overview")
    expect(page.locator("#ovDonut .donut-legend")).to_contain_text("Unclassified75.0 %")
