from copy import deepcopy
import json

from experiments.prompt_interventions.data import (
    _leaf_differences,
    _move_api_group,
    _replace_text,
    rendered_chat,
    _letter_identifier,
)


def test_rendered_chat_has_complete_answer_boundary():
    prompt = rendered_chat("system", "user")
    assert prompt.endswith("<|im_start|>assistant\n")
    assert prompt.count("<|im_start|>") == 3
    assert prompt.count("<|im_end|>") == 2


def test_letter_id_preserves_prefix_length_and_is_deterministic():
    old = "app_130149760301"
    new = _letter_identifier(old, "fixed-anchor")
    assert new == _letter_identifier(old, "fixed-anchor")
    assert new.startswith("app_") and len(new) == len(old)
    assert new.split("_")[-1].isascii() and new.split("_")[-1].islower()
    assert new.split("_")[-1].isalpha()


def test_id_replacement_round_trips_nested_and_embedded_values():
    original = {"id": "app_111", "path": "/applications/app_111",
                "rows": [{"snapshot_id": "snap_222"}]}
    mapping = {"app_111": "app_333", "snap_222": "snap_444"}
    changed = _replace_text(original, mapping)
    restored = _replace_text(changed, {value: key for key, value in mapping.items()})
    assert restored == original


def test_api_group_move_preserves_pair_bindings_and_within_group_order():
    evidence = {
        "schema": [{"api": "a"}, {"api": "b"}, {"api": "c"}],
        "requests": [
            {"api": "a", "id": 1}, {"api": "b", "id": 2},
            {"api": "b", "id": 3}, {"api": "c", "id": 4},
        ],
        "responses": [
            {"api": "a", "id": 1}, {"api": "b", "id": 2},
            {"api": "b", "id": 3}, {"api": "c", "id": 4},
        ],
    }
    changed, old_order, new_order = _move_api_group(evidence, "c", 0)
    assert old_order == ["a", "b", "c"]
    assert new_order == ["c", "a", "b"]
    assert [row["api"] for row in changed["schema"]] == new_order
    assert [(q["api"], q["id"]) for q in changed["requests"]] == [
        ("c", 4), ("a", 1), ("b", 2), ("b", 3)]
    assert changed["requests"] == changed["responses"]
    assert evidence["schema"][0]["api"] == "a"


def test_leaf_diff_identifies_exactly_one_active_value():
    before = {"rows": [{"id": "x", "active": True}, {"id": "y", "active": False}]}
    after = deepcopy(before)
    after["rows"][1]["active"] = True
    assert _leaf_differences(before, after) == [{
        "path": ["rows", 1, "active"], "old": False, "new": True}]


def test_all_api_moves_preserve_binding_and_have_adjacent_aliases():
    for n in (3, 6):
        order = [str(i) for i in range(n)]
        evidence = {k: [{"api": name, "value": name} for name in order]
                    for k in ("schema", "requests", "responses")}
        unique = set()
        for source in range(n):
            for target in range(n):
                if source == target:
                    continue
                changed, before, after = _move_api_group(evidence, order[source], target)
                assert before == order and after.index(order[source]) == target
                assert [name for name in after if name != order[source]] == [name for name in order if name != order[source]]
                assert changed["requests"] == changed["responses"] == changed["schema"]
                assert sorted(changed["schema"], key=lambda row: row["api"]) == evidence["schema"]
                unique.add(tuple(after))
        assert len(unique) == (n - 1) ** 2
