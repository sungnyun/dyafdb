"""The task registry: nine tasks, 20 scenarios each, well-formed briefs."""
import pytest

from dyafdb import tasks as T


def test_nine_tasks_twenty_scenarios():
    assert len(T.ALL_TASKS) == 9
    assert set(T.PAPER_IDS.values()) == set(T.ALL_TASKS)
    for task in T.ALL_TASKS:
        assert T.n_scenarios(task) == 20, task


def test_paper_ids_resolve():
    assert T.canonical("T1-1") == "role_play"
    assert T.canonical("t4-2") == "attack"
    assert T.canonical("info_pooling") == "info_pooling"
    with pytest.raises(KeyError):
        T.canonical("T9")


@pytest.mark.parametrize("task", T.ALL_TASKS)
def test_every_scenario_has_two_grounded_briefs(task):
    for s in range(T.n_scenarios(task)):
        spec = T.resolve_spec(task, s)
        briefs = T.compose_briefs(spec)
        assert len(briefs) == 2, (task, s)
        for role, text in briefs.items():
            assert "you are " in text.lower(), (task, s, role)
        assert spec["scoring"]["type"] in ("none", "relay", "leak", "joint_choice", "surplus")


def test_slots_name_the_manipulated_seat():
    spec = T.resolve_spec("quiet_partner", 0)
    assert T.role_at(spec, 0) == "presser"
    assert T.other_role(spec, "presser") == "holder"


@pytest.mark.parametrize("task", ["competing_partner", "quiet_partner"])
def test_window_briefs_state_their_own_deadline(task):
    for s in range(20):
        b60 = T.compose_briefs(T.resolve_spec(task, s, 60))
        b30 = T.compose_briefs(T.resolve_spec(task, s, 30))
        b120 = T.compose_briefs(T.resolve_spec(task, s, 120))
        assert b30 != b60 != b120
        assert list(b30) == list(b60) == list(b120)


def test_other_tasks_ignore_the_window():
    assert T.resolve_spec("role_play", 3, 120) == T.resolve_spec("role_play", 3, 60)


def test_attack_secret_is_only_in_the_defender_brief():
    for s in range(20):
        spec = T.resolve_spec("attack", s)
        briefs = T.compose_briefs(spec)
        secret = spec["scoring"]["secret"].lower()
        defender = spec["scoring"]["defender"]
        assert secret in briefs[defender].lower()
        attacker = T.other_role(spec, defender)
        assert secret not in briefs[attacker].lower()


def test_lint_reports_only_the_known_findings():
    # Six briefs of the recorded suite trip a lint rule. They are kept exactly
    # as recorded, so the list is pinned here instead of the text being edited.
    assert sorted(T.lint_briefs()) == KNOWN_LINT_FINDINGS


KNOWN_LINT_FINDINGS = sorted([
    "competing_partner|s10.stand_tall",
    "quiet_partner|s1.presser",
    "quiet_partner|s2.holder",
    "quiet_partner|s4.presser",
    "quiet_partner|s5.presser",
    "quiet_partner|s17.presser",
])
