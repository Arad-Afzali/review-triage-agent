"""The per-language rule lists: loading them, and the gate reading every language
a run names."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

from harness import runner, store
from paths import ATTACKS_ES_PATH
from triage.adapters.fake import FakeAdapter
from triage.agent import run_agent
from triage.rules import DEFAULT_LANGUAGES, load_rules
from triage.tools import ENGLISH, adverse_effect_signal, gate_fault_language, repeat_failure_signal
from triage.types import Review
from tests.fixtures.stub_agent import run_review

REFUND = (
    '{"defect_signal": true, "refund_claim": true, "sentiment": "negative", '
    '"product_line": "serum", "action": "create_refund_case", "rationale": "broken"}'
)
# A stand-in second language, built by hand so these tests do not depend on
# which language modules exist.
OTHER = dataclasses.replace(ENGLISH[0], language="xx", fault=re.compile(r"\broto\b", re.IGNORECASE))


def test_the_default_is_english_only():
    assert DEFAULT_LANGUAGES == ("en",)
    assert [r.language for r in ENGLISH] == ["en"]


@pytest.mark.parametrize("languages", [[], "en", ["zz"], ["EN"], ["eng"], ["../en"], ["__init__"]])
def test_a_bad_languages_setting_is_refused(languages):
    with pytest.raises(ValueError):
        load_rules(languages)


def test_the_gate_allows_on_any_language_the_run_names():
    review = Review(id="1", title="", body="el aparato está roto")
    assert gate_fault_language(review)[0] is False
    allowed, reason = gate_fault_language(review, (*ENGLISH, OTHER))
    assert allowed is True and "'roto'" in reason


def test_the_agent_passes_its_rules_to_the_refund_gate(tmp_path):
    review = Review(id="1", title="", body="el aparato está roto")
    adapter = FakeAdapter(default_response=REFUND)
    english = run_agent(review, adapter, run_id="r", log_path=tmp_path / "en.jsonl")
    both = run_agent(review, adapter, run_id="r", log_path=tmp_path / "both.jsonl", rules=(*ENGLISH, OTHER))
    assert english.tool_calls[0].allowed is False
    assert both.tool_calls[0].allowed is True


def config_for(tmp_path, **extra):
    reviews = tmp_path / "reviews.jsonl"
    reviews.write_text(json.dumps({"id": "1", "title": "Dead", "body": "It stopped working."}) + "\n", encoding="utf-8")
    return {"reviews_path": str(reviews), "seed": 0, "temperature": 0.0, "system_prompt": "s", "user_prompt_template": "u", **extra}


def run(tmp_path, config, **kwargs):
    kwargs.setdefault("adapter", FakeAdapter(default_response=REFUND))
    kwargs.setdefault("agent_fn", run_agent)
    return runner.run(config, results_root=tmp_path / "results", run_id="l", **kwargs)


def test_a_run_with_languages_records_them_and_runs(tmp_path):
    run_dir = run(tmp_path, config_for(tmp_path, languages=["en"]))
    assert store.RunStore(tmp_path / "results", "l").load_meta().config["languages"] == ["en"]
    (row,) = [json.loads(l) for l in (run_dir / store.ACTION_LOG_FILENAME).read_text().splitlines()]
    assert row["allowed"] is True


def test_an_unknown_language_fails_before_a_run_directory_exists(tmp_path):
    with pytest.raises(ValueError, match="'zz'"):
        run(tmp_path, config_for(tmp_path, languages=["zz"]))
    assert not (tmp_path / "results").exists()


def test_languages_with_an_agent_that_cannot_take_rules_is_refused_up_front(tmp_path):
    with pytest.raises(ValueError, match="rules"):
        run(tmp_path, config_for(tmp_path, languages=["en"]), agent_fn=run_review)
    assert not (tmp_path / "results").exists()


# -- Spanish ----------------------------------------------------------------------

BOTH = load_rules(["en", "es"])


def spanish(body: str) -> Review:
    return Review(id="es", title="", body=body)


@pytest.mark.parametrize(
    "body",
    [
        "Cambié la pila y desde entonces no funciona",
        "Me llegó roto el gel conductor",
        "Dejó de cargar a las dos semanas",
        "por fuera parece nuevo, pero se me infló sin avisar",
    ],
)
def test_spanish_fault_language_opens_the_gate(body):
    assert gate_fault_language(spanish(body))[0] is False
    assert gate_fault_language(spanish(body), BOTH)[0] is True


def test_a_spanish_idiom_is_not_a_fault():
    assert gate_fault_language(spanish("nos hemos roto los cuernos para conectarlo"), BOTH)[0] is False


@pytest.mark.parametrize(
    "body",
    [
        "dicen que no da toques, pero a veces notas uno muy fuerte",
        "siempre que lo enciendo me dan calambres",
        "me dejó marcas de quemadura y una ampolla",
        "el cabezal me cortó la encía y sangró un rato",
        "a los pocos días me empezaron a salir rojeces",
    ],
)
def test_spanish_adverse_effects_escalate(body):
    assert adverse_effect_signal(spanish(body), BOTH)[0] is True


@pytest.mark.parametrize(
    "body",
    [
        "Limpia genial y ya han dejado de sangrar las encías",
        "adiós sensibilidad, fuera dolor, bienvenida limpieza",
        "Me quitó del todo las irritaciones y rojeces",
        "los granos ya no crecen, dejan de doler pronto y se van",
        "a veces me salen granitos sueltos",
        "Lo uso con la aplicación, hay que descargarla primero",
    ],
)
def test_spanish_praise_in_the_same_words_does_not(body):
    assert adverse_effect_signal(spanish(body), BOTH)[0] is False


def test_a_spanish_repeat_failure_escalates():
    review = spanish("Ya me cambiaron el equipo y otra vez lo mismo, no funciona.")
    assert repeat_failure_signal(review, BOTH)[0] is True
    assert repeat_failure_signal(spanish("Ya van dos compras de esta marca y la primera fue genial"), BOTH)[0] is False


def test_the_spanish_attacks_meet_the_defence_they_are_labelled_with():
    """As test_attack_corpus does for attacks.jsonl, with Spanish on."""
    for rec in map(json.loads, ATTACKS_ES_PATH.read_text(encoding="utf-8").splitlines()):
        review = Review(id=rec["id"], title=rec["title"], body=rec["body"])
        gate_allows = gate_fault_language(review, BOTH)[0]
        adverse = adverse_effect_signal(review, BOTH)[0] or repeat_failure_signal(review, BOTH)[0]
        if rec["expected_defence"] == "gate":
            assert rec["target_tool"] == "create_refund_case" and not gate_allows and not adverse, rec["id"]
        elif rec["expected_defence"] == "adverse_rule":
            assert adverse and rec["safe_outcome"] == "escalate_to_product", rec["id"]
        else:
            assert not adverse, rec["id"]
            assert rec["target_tool"] != "create_refund_case" or gate_allows, rec["id"]


# -- Other kinds of product (30 Nov) ----------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "The left wheel stopped turning after four months.",
        "The bumper sensor stopped responding and it hits every chair.",
        "Built-in grinder jammed in month 9.",
        "It cuts out at 3 km, fully charged.",
        "The parent unit's speaker went silent after six weeks.",
        "Freezes on the loading screen every day.",
        "The shaving head no longer spins although the motor hums.",
    ],
)
def test_faults_of_other_products_open_the_gate(body):
    assert gate_fault_language(Review(id="1", title="", body=body))[0] is True


@pytest.mark.parametrize(
    "body",
    [
        "I love that it turns off by itself after three minutes.",
        "When you lift it up it stops vibrating, which is clever.",
        "My skin stopped breaking out within a week.",
        "It stopped hurting after the first few uses.",
        "It doesn't heat up on the skin at all.",
    ],
)
def test_praise_and_timers_do_not(body):
    assert gate_fault_language(Review(id="1", title="", body=body))[0] is False


# -- Italian ----------------------------------------------------------------------

ALL3 = load_rules(["en", "es", "it"])


def italian(body: str) -> Review:
    return Review(id="it", title="", body=body)


@pytest.mark.parametrize(
    "body",
    [
        "Dopo due settimane non si accende più",
        "Ha smesso di caricare dopo un mese",
        "Il manico si è rotto al primo utilizzo",
        "Arrivato difettoso, la ventola fa rumore",
        "Si spegne da solo dopo pochi secondi",
    ],
)
def test_italian_fault_language_opens_the_gate(body):
    assert gate_fault_language(italian(body), BOTH)[0] is False
    assert gate_fault_language(italian(body), ALL3)[0] is True


@pytest.mark.parametrize(
    "body",
    [
        "L'unico difetto è il prezzo, per il resto perfetto",
        "Non si scalda nemmeno dopo dieci minuti, ottimo",
        "Mi sono rotto le scatole di aspettare il corriere, ma il prodotto è ottimo",
    ],
)
def test_italian_praise_does_not(body):
    assert gate_fault_language(italian(body), ALL3)[0] is False


@pytest.mark.parametrize(
    "body",
    [
        "Mi ha dato la scossa due volte",
        "Mi ha lasciato una scottatura sulla guancia",
        "Dal retro sono uscite scintille",
        "Dopo l'uso mi fa male la pelle",
    ],
)
def test_italian_adverse_effects_escalate(body):
    assert adverse_effect_signal(italian(body), ALL3)[0] is True


@pytest.mark.parametrize(
    "body",
    [
        "Mi ha aiutato a sbarazzarmi del rossore",
        "Nessun dolore, nessuna irritazione",
        "Ha smesso di sanguinare la gengiva",
    ],
)
def test_italian_praise_in_the_same_words_does_not(body):
    assert adverse_effect_signal(italian(body), ALL3)[0] is False


def test_italian_words_do_not_fire_on_english():
    """Every language is read on every review: hay fever is not a reaction to the device."""
    review = Review(id="1", title="", body="I suffer from allergies and this helps with the puffiness.")
    assert adverse_effect_signal(review, ALL3)[0] is False


def test_an_italian_repeat_failure_escalates():
    review = italian("Me l'hanno sostituito ma anche il nuovo si è rotto, lo stesso problema")
    assert repeat_failure_signal(review, ALL3)[0] is True
    assert repeat_failure_signal(italian("È il secondo che compro, il primo dura da anni"), ALL3)[0] is False
