# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the geo3k math-answer grader.

Covers the two-tier equivalence (string normalization + symbolic) and guards
against over-counting. Run: python3 tests/unit/test_math_grader.py
"""

import asyncio
import importlib.util
import threading
from pathlib import Path

import pytest

_MG = Path(__file__).resolve().parents[2] / "examples" / "python" / "utils" / "math_grader.py"
_spec = importlib.util.spec_from_file_location("math_grader", _MG)
mg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mg)

# Must be judged EQUAL (resolvable by string/normalization, no sympy).
MATCH = [
    ("36", r"36^\circ"),
    (r"36^{\circ}", "36"),
    ("36°", "36"),  # unicode degree
    ("12", "12 cm"),
    ("12cm", "12"),
    ("36 degrees", "36"),
    ("0.5", r"\frac{1}{2}"),
    (r"\frac{1}{2}", "0.5"),
    ("0.5", "1/2"),
    ("30", "x=30"),  # short leading assignment
    ("100", "100"),
    ("3.0", "3"),
    (".5", "0.5"),
    (".05", "0.05"),
]

# Must be judged EQUAL but only via sympy (skipped if sympy absent).
MATCH_SYMPY = [
    (r"\sqrt{12}", r"2\sqrt{3}"),
    (r"2\sqrt{3}", r"\sqrt{12}"),
    ("1/2", "0.50"),
    ("-.5", "-0.5"),
    ("+.5", "0.5"),
]

# Must be judged DIFFERENT — over-count guard.
NOMATCH = [
    ("36", "37"),
    ("0.5", "0.6"),
    ("12 cm", "13 cm"),
    (r"2\sqrt{3}", r"3\sqrt{2}"),
    ("", "5"),
    ("5", ""),
    ("36", "360"),
    ("1/3", "2/6"),  # unreduced fractions must match exactly
]


@pytest.mark.parametrize("first,last", [(r"\boxed", r"\fbox"), (r"\fbox", r"\boxed")])
@pytest.mark.parametrize("trailing", ["", r" and an unfinished \boxed{9", r" and an unfinished \fbox{9"])
def test_score_response_uses_last_balanced_answer_across_box_types(first, last, trailing):
    response = first + "{7} then " + last + r"{\frac{1}{2}}" + trailing

    result = mg.score_response(response, "", {"ground_truth": "0.5"})
    assert result["prediction"] == r"\frac{1}{2}"
    assert result["reward"] == 1.0
    assert mg.score_response(response, "", {"ground_truth": "7"})["reward"] == 0.0


@pytest.mark.parametrize("prompt", ["What is 1 * 7?", r"Check \boxed{7}."])
@pytest.mark.parametrize("response", ["", "I do not know."])
def test_score_response_does_not_extract_an_answer_from_the_prompt(prompt, response):
    result = mg.score_response(prompt + response, prompt, {"ground_truth": "7"})

    assert result["reward"] == 0.0
    assert result["prediction"] == ""
    assert result["missing_answer"] == 1.0


@pytest.mark.parametrize("answer", [".5", "-.5", "+.5", ".05"])
def test_numeric_fallback_preserves_leading_decimal_point(answer):
    response = "Computing the ratio gives " + answer

    result = mg.score_response(response, "", {"ground_truth": "5"})
    assert result["prediction"] == answer
    assert result["reward"] == 0.0


@pytest.mark.parametrize("response", ["That gives...5", "That gives..5", "That gives... 5"])
def test_numeric_fallback_does_not_treat_ellipsis_as_decimal_point(response):
    result = mg.score_response(response, "", {"ground_truth": "5"})
    assert result["prediction"] == "5"
    assert result["reward"] == 1.0
    assert mg.score_response(response, "", {"ground_truth": "0.5"})["reward"] == 0.0


@pytest.mark.parametrize(
    "response,expected",
    [("version 1.2.3 is out", "3"), ("See Theorem 2.3.1", "1"), ("see Fig.2", "2"), ("Option No.5", "5")],
)
def test_numeric_fallback_keeps_dotted_identifiers_as_integers(response, expected):
    # A point glued to a digit or a letter is a separator, not a decimal point: the trailing part stays an integer.
    result = mg.score_response(response, "", {"ground_truth": expected})
    assert result["prediction"] == expected
    assert result["reward"] == 1.0
    assert mg.score_response(response, "", {"ground_truth": "0." + expected})["reward"] == 0.0


@pytest.mark.parametrize(
    "response,expected,target",
    [
        ("So there are 1,000 apples.", "1,000", "1000"),
        ("She has 1,234,567 coins", "1,234,567", "1234567"),
        ("So x = -1,000", "-1,000", "-1000"),
        ("It costs 3,000.5 dollars", "3,000.5", "3000.5"),
        ("from 10,000 up to 20,000", "20,000", "20000"),
    ],
)
def test_numeric_fallback_reads_thousands_separators_as_one_number(response, expected, target):
    # Split at the comma, the last group alone was the answer: "1,000" scored as 0 and "1,500" as 500.
    result = mg.score_response(response, "", {"ground_truth": target})
    assert result["prediction"] == expected
    assert result["reward"] == 1.0
    last_group = expected.rsplit(",", 1)[1]
    assert mg.score_response(response, "", {"ground_truth": last_group})["reward"] == 0.0


@pytest.mark.parametrize(
    "response,expected",
    [
        ("pick 1,2,3", "3"),
        ("the roots are 2,5 and 3", "3"),
        ("digits 1,2345", "2345"),  # four digits after the comma: not a thousands group
    ],
)
def test_numeric_fallback_keeps_comma_lists_split(response, expected):
    assert mg.score_response(response, "", {"ground_truth": expected})["prediction"] == expected


@pytest.mark.parametrize(
    "answer,target,reward,needs_latex",
    [
        ("64 ft", "64", 1.0, False),
        (r"64\,\mathrm{ft}", "64", 1.0, True),
        ("8.5 in", "8.5", 1.0, False),
        ("64 feet", "64", 1.0, False),
        ("65 ft", "64", 0.0, False),
        ("64ft", "64", 1.0, False),
        ("64 ft + 1", "64", 0.0, False),
        ("3 m", "3", 0.0, False),
        (r"2\sqrt{3} ft", r"2\sqrt{3}", 1.0, False),
        ("3 in", r"3\mathrm{in}", 1.0, True),
    ],
)
def test_score_response_grades_unit_suffixes(answer, target, reward, needs_latex):
    if needs_latex:
        pytest.importorskip("pylatexenc")
    result = mg.score_response(rf"\boxed{{{answer}}}", "", {"ground_truth": target})
    assert result["reward"] == reward


@pytest.mark.parametrize("prompt", ["", "What is 1 * 7?"])
@pytest.mark.parametrize(
    "response,target,reward",
    [(r"\boxed{7}", "7", 1.0), (r"\boxed{8}", "7", 0.0), (r"\boxed{\frac{1}{2}}", "0.5", 1.0), ("7", "7", 1.0)],
)
def test_score_response_grades_the_response_with_or_without_a_prompt(prompt, response, target, reward):
    result = mg.score_response(prompt + response, prompt, {"ground_truth": target})

    assert result["reward"] == reward
    assert result["missing_answer"] == 0.0


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "answer,target,reward",
    [
        ("7 3/4", "31/4", 1.0),
        ("7 3/4", "73/4", 0.0),
        ("7  3 / 4", "73/4", 0.0),
        ("-7 3/4", "-31/4", 1.0),
        ("-7 3/4", "-73/4", 0.0),
        ("-7 3/4", "-25/4", 0.0),
        ("17 13/14", "251/14", 1.0),
        ("17 13/14", "1713/14", 0.0),
    ],
)
def test_score_response_preserves_mixed_numbers(answer, target, reward, reverse):
    if reward:
        pytest.importorskip("sympy")
    if reverse:
        answer, target = target, answer

    result = mg.score_response(r"\boxed{" + answer + "}", "", {"ground_truth": target})

    assert result["reward"] == reward


@pytest.mark.parametrize(
    "answer,target,reward",
    [
        (r"25\,\text{cm}^2", "25", 1.0),
        (r"25\,\text{cm}^{2}", "25", 1.0),
        (r"25\,\mathrm{~cm}^2", "25", 1.0),
        (r"25\,\mathrm{cm^{2}}", "25", 1.0),
        (r"16\pi\,\text{inches}^2", r"16\pi", 1.0),
        (r"3.5\,\text{cm}^2", "12.25", 0.0),  # the exponent belongs to the unit, not to 3.5
        (r"26\,\text{cm}^2", "25", 0.0),
        (r"5^2\,\text{cm}^2", "25", 0.0),  # an integer still needs an exact match
        (r"3.5^{2}", "12.25", 1.0),  # an exponent on the number is kept
    ],
)
def test_score_response_drops_the_exponent_of_a_unit(answer, target, reward):
    pytest.importorskip("sympy")
    pytest.importorskip("pylatexenc")
    assert mg.score_response(rf"\boxed{{{answer}}}", "", {"ground_truth": target})["reward"] == reward


@pytest.mark.parametrize(
    "answer,target,reward,needs_latex",
    [
        (r"108.5\,\text{square inches}", "108.5", 1.0, True),
        ("108.5 square units", "108.5", 1.0, False),
        ("12 units", "12", 1.0, False),
        ("64 sq. units", "64", 1.0, False),
        ("64 sq ft", "64", 1.0, False),
        ("64 cubic centimeters", "64", 1.0, False),
        ("64 ft^2", "64", 1.0, False),
        (r"3.5\,\text{in}^2", "3.5", 1.0, True),
        (r"3.5\,\text{in}^2", "12.25", 0.0, True),  # the exponent belongs to the unit, not to 3.5
        ("64", r"64\text{ square units}", 1.0, False),
        ("65 square units", "64", 0.0, False),
        ("64 square units + 1", "64", 0.0, False),
        ("square pyramid", "pyramid", 0.0, False),  # a word on its own is not a unit
        ("unit circle", "circle", 0.0, False),
    ],
)
def test_score_response_grades_area_and_volume_units(answer, target, reward, needs_latex):
    if needs_latex:
        pytest.importorskip("pylatexenc")
    assert mg.score_response(rf"\boxed{{{answer}}}", "", {"ground_truth": target})["reward"] == reward


def test_math_env_grading_keeps_event_loop_responsive(monkeypatch):
    agent_path = Path(__file__).resolve().parents[2] / "examples" / "python" / "agents" / "math.py"
    spec = importlib.util.spec_from_file_location("math_agent", agent_path)
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)

    started = threading.Event()
    release = threading.Event()
    timed_out = threading.Event()

    def slow_grader(*args):
        started.set()
        if not release.wait(timeout=1):
            timed_out.set()
        return {"reward": 1.0, "missing_answer": 0.0}

    monkeypatch.setattr(agent._GRADER, "score_response", slow_grader)

    async def run_step():
        task = asyncio.create_task(agent.MathEnv().step({"action_text": "answer", "label": "1"}))
        while not started.is_set():
            await asyncio.sleep(0)
        loop_remained_responsive = not timed_out.is_set()
        release.set()
        return await task, loop_remained_responsive

    result, loop_remained_responsive = asyncio.run(run_step())

    assert result.reward.item() == 1.0
    assert loop_remained_responsive


def test_answer_equivalence() -> None:
    fails = []
    for a, b in MATCH:
        if not mg.answers_match(a, b):
            fails.append(f"EXPECTED MATCH but differ: {a!r} vs {b!r}")
    for a, b in NOMATCH:
        if mg.answers_match(a, b):
            fails.append(f"EXPECTED DIFFER but match: {a!r} vs {b!r}")

    # Balanced \boxed extraction through the public scoring entry point.
    r = mg.score_response(r"\boxed{36^\circ}", "", {"ground_truth": "36"})
    if r["reward"] != 1.0:
        fails.append(f"score_response boxed-degree reward={r['reward']} (expected 1.0)")

    assert not fails, "\n".join(fails)


def test_answer_equivalence_sympy() -> None:
    """The cases that need sympy and pylatexenc: skipped, not silently passed, without them."""
    pytest.importorskip("sympy")
    pytest.importorskip("pylatexenc")
    fails = []
    for a, b in MATCH_SYMPY:
        if not mg.answers_match(a, b):
            fails.append(f"EXPECTED MATCH (sympy) but differ: {a!r} vs {b!r}")

    rs = mg.score_response(r"\boxed{\frac{1}{2}}", "", {"ground_truth": "0.5"})
    if rs["reward"] != 1.0:
        fails.append(f"score_response nested-boxed reward={rs['reward']} (expected 1.0)")

    assert not fails, "\n".join(fails)


def test_unclosed_latex_nest_is_wrong_and_returns() -> None:
    """Tolerant parsing takes twice as long per group left open: these 40 would not return."""
    pytest.importorskip("pylatexenc")
    assert not mg.answers_match(r"\boxed{ \frac{The maximum is " * 40, r"\frac{1}{4}")
    assert mg._normalize(r"\frac{1}{2") == "1/2"  # a short answer is still repaired


@pytest.mark.parametrize(
    "answer",
    [
        "2**2**2**2**2**2",  # a tower of powers in Python notation
        "2^{-9^9}",  # ... and in LaTeX, behind a sign
        "9**100000000",  # a long exponent
        "10^{-99999999}",
        "1e9999999",
        "99999999!",  # the factorial of a large number
        "(20!)!",  # ... of a factorial
        "(9^9)!",  # ... of a power
        pytest.param("0." + "3" * 50000, id="runaway decimal"),
    ],
)
def test_answer_sympy_cannot_finish_is_not_evaluated(answer):
    """sympy does not return on any of these in useful time: the filter has to stop them before it starts."""
    assert not mg._should_allow_eval(f"(0.5)-({mg._normalize(answer)})")
    assert not mg.answers_match(answer, "0.5")


@pytest.mark.parametrize(
    "answer,target",
    [
        ("2^{-10}", r"\frac{1}{1024}"),
        ("(1/2)**10", r"\frac{1}{1024}"),
        ("2**(1/2)", r"\sqrt{2}"),
        (r"3 \times 10^{-2}", "0.03"),
        ("2.5e-3", "0.0025"),
        (r"\frac{3!}{4!}", "0.25"),
        (r"\frac{(n+1)!}{n!}", "n+1"),
        ("(x^2+1)^2", "x^4+2x^2+1"),
    ],
)
def test_eval_filter_keeps_small_powers_and_factorials(answer, target):
    pytest.importorskip("sympy")
    pytest.importorskip("pylatexenc")
    assert mg.answers_match(answer, target)


@pytest.mark.parametrize(
    "response,target,expected_prediction,expected_reward",
    [
        ("<think>180 - 144 = 36</think><answer>36</answer>", "36", "36", 1.0),
        ("<think>angle</think>\n<answer>\n36^\\circ\n</answer>", "36", "36^\\circ", 1.0),
        (r"<answer>\boxed{\frac{1}{2}}</answer>", "0.5", r"\frac{1}{2}", 1.0),
        (r"<think>First guess \boxed{7}</think><answer>36</answer>", "36", "36", 1.0),
        ("<answer>7</answer> then <answer>36</answer> and truncated <answer>9", "36", "36", 1.0),
        # A tag that is only mentioned does not pair with the real answer's closing tag
        ("The result goes in <answer> tags: <answer>36</answer>", "36", "36", 1.0),
        (r"In <answer> tags, not \boxed{7}: <answer>36</answer>", "36", "36", 1.0),
        ("There were 5 unanswered questions; final answer: 36", "36", "36", 1.0),
        ("The answer is x > 3", "x > 3", "x > 3", 1.0),  # an inequality is kept whole
        (r"\boxed{x<=3}", "3", "x<=3", 0.0),
        (r"\boxed{x>=3}", "3", "x>=3", 0.0),
        (r"\boxed{x<=3}", "x>=3", "x<=3", 0.0),
        (r"\boxed{x!=3}", "3", "x!=3", 0.0),
        (r"\boxed{x <= 3}", "3", "x <= 3", 0.0),
        (r"\boxed{x = 3}", "3", "x = 3", 1.0),
        # Markdown bold on the "Answer:" line the DAPO prompts ask for
        ("**Answer:** 34", "34", "34", 1.0),
        ("**Answer: 34**", "34", "34", 1.0),
        ("Answer: **34**", "34", "34", 1.0),
        ("**Answer:**\n34", "34", "34", 1.0),
        # "is:" before the answer, and the period that ends the sentence
        ("The final answer is: 12", "12", "12", 1.0),
        ("The answer is : 12", "12", "12", 1.0),
        ("Answer: 12.5.", "12.5", "12.5", 1.0),
        ("Answer: 0.25.", "0.25", "0.25", 1.0),
        ("Answer: **12.5**.", "12.5", "12.5", 1.0),
        ("**Answer: 12.5.**", "12.5", "12.5", 1.0),
        (r"Answer: $\frac{3}{4}$.", r"\frac{3}{4}", r"$\frac{3}{4}$", 1.0),
        # "therefore"/"thus" leading into "the answer": the answer phrase inside is the one read
        ("Therefore the answer is 12.", "12", "12", 1.0),
        ("Thus the final answer is: 12", "12", "12", 1.0),
        ("Therefore answer: 12", "12", "12", 1.0),
        ("Therefore  the answer is 12", "12", "12", 1.0),  # two spaces
        ("Thus x = 5", "5", "x = 5", 1.0),
    ],
)
def test_score_response_extracts_answer_tags_and_word_bounded_phrases(
    response, target, expected_prediction, expected_reward
):
    result = mg.score_response(response, "", {"ground_truth": target})
    assert result["prediction"] == expected_prediction
    assert result["reward"] == expected_reward


def test_a_long_run_of_therefore_the_answer_returns() -> None:
    """The check after "therefore"/"thus" looks a fixed few words ahead, so a long line stays linear."""
    assert mg.score_response("therefore the answer " * 50000, "", {"ground_truth": "12"})["reward"] == 0.0


def test_a_reply_ending_in_a_run_of_newlines_returns() -> None:
    """With the whitespace after "is" matched in two places, these newlines would take minutes to scan."""
    assert mg.score_response("The answer is" + "\n" * 300000, "", {"ground_truth": "12"})["reward"] == 0.0


@pytest.mark.parametrize(
    "prompt,response,expected_prediction",
    [
        # Cut inside the reasoning: its last intermediate number is not an answer.
        ("", "<think>\nLet me see. 6*7 = 42. Now I should double check with", ""),
        ("Question<think>\n", "Let me see. 6*7 = 42. Now I should double check with", ""),  # opened by the template
        ("", "<think>So the answer is 42", ""),
        ("", r"<think>So \boxed{42}", "42"),  # an explicit marker counts anywhere
        # Closed reasoning: what follows it beats a box inside it, which is only the last resort.
        ("", r"<think>maybe \boxed{41}</think> final Answer: 42", "42"),
        ("Question<think>\n", "6*7 = 41?\n</think>\nThe answer is 42", "42"),
        ("", r"<think>So \boxed{42}</think>", "42"),
        ("", "<think>6*7 = 42</think>", ""),
        # Unchanged: a box or a tag after the reasoning, and a plain last number without tags.
        ("", r"<think>6*7 = 41?</think>\boxed{42}", "42"),
        ("", "<think>6*7 = 41?</think><answer>42</answer>", "42"),
        ("", "6*7 is 42", "42"),
    ],
)
def test_score_response_reads_the_answer_after_the_reasoning(prompt, response, expected_prediction):
    result = mg.score_response(prompt + response, prompt, {"ground_truth": "42"})
    assert result["prediction"] == expected_prediction
    assert result["reward"] == (1.0 if expected_prediction else 0.0)
    assert result["missing_answer"] == (0.0 if expected_prediction else 1.0)


@pytest.mark.parametrize("expr", ["1/2", "-3/4", "1./2", "1/2."])
def test_is_frac_accepts_plain_fractions(expr):
    assert mg._is_frac(expr) is True


@pytest.mark.parametrize(
    "expr", ["1/2x", "2/4x", "1/2y", "2/4i", "1/2!", "1/2*", "1a/2", "1.5/2", "1/2.5", ".5/2", "1/.5"]
)
def test_is_frac_rejects_symbolic_and_decimal_expressions(expr):
    assert mg._is_frac(expr) is False


@pytest.mark.parametrize(
    "gt,pred",
    [
        (r"\frac{1}{2}x", r"\frac{2}{4}x"),
        (r"\frac{2}{4}x", r"\frac{1}{2}x"),
        (r"\frac{1}{2}y", r"\frac{2}{4}y"),
        (r"\frac{1}{2}i", r"\frac{2}{4}i"),
        (r"\frac{1}{2}n", r"\frac{2}{4}n"),
    ],
)
def test_grade_answer_equates_unreduced_symbolic_fractions(gt, pred):
    pytest.importorskip("sympy")
    pytest.importorskip("pylatexenc")
    assert mg.grade_answer(pred, gt) is True


def test_grade_answer_keeps_plain_unreduced_fractions_strict():
    assert mg.grade_answer("1/2", "2/4") is False
    assert mg.grade_answer("2/4", "1/2") is False
    assert mg.grade_answer("1./2", "2./4") is False
    assert mg.grade_answer("1/2", "1/2") is True


if __name__ == "__main__":
    test_answer_equivalence()
    test_answer_equivalence_sympy()
