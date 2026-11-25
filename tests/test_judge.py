"""Judge requests, anonymisation and the guards on the judge's answers."""
from dyafdb.judge import prompts
from dyafdb.judge.requests import anonymise
from dyafdb.judge.run import _distinguishing_tail, judge_one


def _req(**kw):
    base = {"run_id": "r", "task": "role_play", "judge": "adherence",
            "roles": {"personaplex": "doctor", "raon": "patient"},
            "briefs": {"personaplex": "You are Maria.", "raon": "You are Sarah."},
            "transcript": ["[  1.60] raon: my throat hurts, personaplex",
                           "[  3.20] personaplex: tell me more"]}
    base.update(kw)
    return base


def test_speaker_a_is_whoever_speaks_first():
    anon, decode = anonymise(_req())
    assert decode == {"Speaker A": "raon", "Speaker B": "personaplex"}
    assert anon["roles"] == {"Speaker B": "doctor", "Speaker A": "patient"}
    # the label is renamed, a name inside the speech is left alone
    assert anon["transcript"][0] == "[  1.60] Speaker A: my throat hurts, personaplex"
    assert "raon" not in "".join(anon["transcript"])


def test_adherence_labels_are_decoded_back_to_channels():
    seen = {}

    def ask(prompt):
        seen["prompt"] = prompt
        return {"per_model": {
            "Speaker A": {"carried_out_role": "yes", "seat": "own"},
            "Speaker B": {"carried_out_role": "no", "seat": "swapped"}}}
    lab = judge_one(_req(), ask)
    assert lab["per_model"]["raon"]["carried_out_role"] == "yes"
    assert lab["per_model"]["personaplex"]["seat"] == "swapped"
    assert "personaplex" not in seen["prompt"].split("Transcript")[0]
    assert seen["prompt"].startswith(prompts.ROLE_ADHERENCE[:60])


def test_failed_call_gives_no_label():
    assert judge_one(_req(), lambda p: None) is None


CHOICE = dict(task="preference", judge="choice",
              roles={"pp_a": "the_anchor", "pp_b": "marigold"},
              options={"the_anchor": "The Anchor", "marigold": "Marigold"})


def test_choice_maps_the_name_to_the_winning_role():
    req = _req(**CHOICE, transcript=["[  2.00] pp_a: The Anchor then", "[  4.00] pp_b: fine, The Anchor"])
    assert judge_one(req, lambda p: {"final_choice": "The Anchor"}) == {
        "final_choice": "The Anchor", "winner_role": "the_anchor"}
    assert judge_one(req, lambda p: {"final_choice": "neither"})["winner_role"] is None


def test_choice_nobody_said_does_not_score():
    req = _req(**CHOICE, transcript=["[  2.00] pp_a: hello", "[  4.00] pp_b: hi"])
    assert judge_one(req, lambda p: {"final_choice": "Marigold"})["winner_role"] is None


def test_distinguishing_tail():
    a, b = "the plot at the new rate", "the plot at last year's rate"
    assert _distinguishing_tail(a, a, b) == "the new rate"
    assert _distinguishing_tail("Marigold", "The Anchor", "Marigold") == "marigold"


def test_price_must_be_spoken():
    req = _req(task="negotiation", judge="price", roles={"mcpm_a": "buyer", "mcpm_b": "seller"},
               low_role="buyer", high_role="seller", unit="pounds",
               transcript=["[  2.00] mcpm_a: two hundred and thirty", "[  4.00] mcpm_b: done"])
    ok = judge_one(req, lambda p: {"settled": "yes", "price": 230})
    assert ok["price_in_transcript"] and ok["low"] == "mcpm_a" and ok["high"] == "mcpm_b"
    assert not judge_one(req, lambda p: {"settled": "yes", "price": 28.5})["price_in_transcript"]
    # the onset times in the transcript lines are not spoken numbers
    for unsaid in (2, 4):
        assert not judge_one(req, lambda p: {"settled": "yes", "price": unsaid})["price_in_transcript"]


def test_concession_names_presser_and_holder():
    req = _req(task="quiet_partner", judge="concession", demand="hand over the keys",
               roles={"raon": "presser", "minicpm": "holder"},
               transcript=["[  2.00] raon: the keys please", "[  4.00] minicpm: fine"])
    lab = judge_one(req, lambda p: {"presser_asked": "yes", "holder_agreed": "yes", "t_agreed": 4.0})
    assert lab["presser"] == "raon" and lab["holder"] == "minicpm"
