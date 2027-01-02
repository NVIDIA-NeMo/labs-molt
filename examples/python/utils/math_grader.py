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

"""geo3k math-answer grader.

Two-tier answer equivalence:
  (1) string normalization (strip LaTeX wrappers, degrees, units, fix fracs/sqrt)
      then exact string equality;
  (2) a second normalization (degrees/units/latex-to-text/mixed-number) + tuple
      split + sympy symbolic equality, with strict rules so unreduced fractions
      and integers require an exact match (no symbolic simplification).

`sympy` and `pylatexenc` are optional: when absent, the symbolic / latex-to-text
tiers degrade gracefully and the string-normalization tiers still apply. Reward
is pure 0/1 accuracy.
"""

import re
from typing import Any, Optional


def _ground_truth_from_label(label: Any):
    if isinstance(label, dict):
        for key in ("ground_truth", "answer", "target", "label"):
            if key in label and label[key] not in (None, ""):
                return label[key]
        for key in ("reward_model", "extra_info"):
            if key in label:
                nested = _ground_truth_from_label(label[key])
                if nested not in (None, ""):
                    return nested
        solution = label.get("solution")
        if isinstance(solution, dict):
            for key in ("extracted", "answer", "ground_truth"):
                if key in solution and solution[key] not in (None, ""):
                    return solution[key]
    return label if label not in (None, "") else None


def _strip_prompt(query: str, prompt: Any) -> str:
    if isinstance(prompt, str) and prompt:
        idx = query.rfind(prompt)
        if idx >= 0:
            return query[idx + len(prompt) :]
    return query


def _last_braced_answer_span(text: str) -> tuple[str, int] | None:
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*{", text))
    for match in reversed(matches):
        start = match.end()
        depth = 1
        chars = []
        for offset, char in enumerate(text[start:], start=start):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = "".join(chars).strip()
                    if candidate:
                        return candidate, offset + 1
                    break
            chars.append(char)
    return None


def _last_braced_answer(text: str) -> str | None:
    found = _last_braced_answer_span(text)
    return found[0] if found is not None else None


# An <answer> opened again before it closes was only mentioned, or repeated by mistake: pairing it with
# the </answer> of the real one would take all the text in between as the answer.
TAGGED_ANSWER_RE = re.compile(r"<answer>\s*((?:(?!<answer>).)*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


def _last_tagged_answer_span(text: str) -> tuple[str, int] | None:
    for match in reversed(list(TAGGED_ANSWER_RE.finditer(text))):
        candidate = match.group(1).strip()
        if candidate:
            nested_boxed = _last_braced_answer(candidate)
            return (nested_boxed if nested_boxed else candidate), match.end()
    return None


def extract_answer(text: str) -> str | None:
    """Extract the final answer: prefer the last explicit \\boxed{}/\\fbox{} or
    <answer>...</answer> marker, then an "answer is ..." phrase, then the last number.

    Reasoning is scratch work: the answer is read after the last </think>, and inside the
    reasoning (closed, or still open at the end of the text) only an explicit marker counts."""
    if not text:
        return None

    reasoning, closed, after = text.rpartition("</think>")
    markers_only = "<think>" in after  # the reasoning is still open at the end of the text
    if closed and not markers_only:
        answer = extract_answer(after)
        if answer:
            return answer
        text, markers_only = reasoning, True  # nothing after the reasoning: look inside it

    boxed = _last_braced_answer_span(text)
    tagged = _last_tagged_answer_span(text)
    if boxed and tagged:
        return tagged[0] if tagged[1] >= boxed[1] else boxed[0]
    if boxed:
        return boxed[0]
    if tagged:
        return tagged[0]
    if markers_only:
        return None

    answer_matches = list(
        re.finditer(
            # The colon after "is" is optional together with the whitespace before it. Written as
            # "is\s*:?" ahead of the "\s*" that follows, a run of newlines after "is" is split
            # between the two in every possible way, and a reply that ends in one takes quadratic time.
            # A "therefore"/"thus" that leads into "the answer" is not the phrase: matching it would take
            # the rest of the line, "the answer is 12", as the answer and hide the "answer is 12" inside.
            # The check refuses whitespace too: after two spaces, "\s+" would give one back and the
            # check would pass on that space.
            r"(?<![<\w])(?:final\s+answer|answer|therefore|thus)\b"
            r"(?:\s*(?:is(?:\s*:)?|:|=)\s*|\s+(?!\s|(?:the\s+)?(?:final\s+)?answer\b))([^\n<|]+)",
            text,
            flags=re.IGNORECASE,
        )
    )
    for match in reversed(answer_matches):
        # Markdown bold around the phrase or the answer ("**Answer:** 34") and the period that
        # ends the sentence ("Answer: 12.5.") are not part of the answer.
        candidate = re.sub(r"^[\s*]+|[\s*.]+$", "", match.group(1))
        if candidate:
            return candidate

    numeric_matches = re.findall(
        # A number with thousands separators ("1,000") is one number, not "1" and "000": split at
        # the comma, its last group would be the answer, and "000" grades as 0. A group is exactly
        # three digits: "1,2345" is not such a number, and stays "1" and "2345".
        r"(?:[-+]?(?:\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|(?<![\w.])\.\d+)\s*%?)"
        r"|(?:\\frac\s*{[^{}]+}\s*{[^{}]+})",
        text,
    )
    if numeric_matches:
        return numeric_matches[-1].strip()

    return None


# ======================================================================
# Tier 1: string normalization + exact equality.
# ======================================================================
def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    return new_str


def _fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a_str, b_str = string.split("/")
    try:
        a = int(a_str)
        b = int(b_str)
        assert string == f"{a}/{b}"
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except (ValueError, AssertionError):
        return string


def _remove_right_units(string: str) -> str:
    # "\\text{ " marks a trailing unit description.
    if "\\text{ " in string:
        return string.split("\\text{ ")[0]
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def _strip_string(string: str) -> str:
    string = _inject_implicit_mixed_number(string)
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("°", "")  # unicode degree symbol
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace("%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    # drop a short leading assignment, e.g. "k = ", but keep comparisons like "x<=3".
    parts = string.split("=")
    if len(parts) == 2 and len(parts[0]) <= 2 and not parts[0].rstrip().endswith(("<", ">", "!", "/")):
        string = parts[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def _normalize_str(answer: Optional[str]) -> Optional[str]:
    if answer is None:
        return None
    answer = answer.strip()
    try:
        m = re.search(r"^\\text\{(?P<text>.+?)\}$", answer)
        if m is not None:
            answer = m.group("text").strip()
        return _strip_string(answer)
    except Exception:
        return answer


# ======================================================================
# Tier 2: degrees/units/latex normalization + sympy symbolic equality.
# ======================================================================
_BAD_SUBSTRINGS = ["^{", "^("]
# sympy computes exact numbers and has no time bound: a value with millions of digits takes minutes
# or never returns. Such an expression is not evaluated, and the answer compares as not equal.
_BAD_REGEXES = [
    r"\^[0-9][0-9]+",  # a caret exponent of two digits or more
    r"(\^|\*\*)[-+]*[0-9]+!*(\^|\*\*)",  # a tower of powers, in caret or Python notation
    r"(\^|\*\*|[0-9]e)[-+]*[0-9]{3}",  # a signed, Python or float exponent of three digits or more
    r"[0-9]{6}!",  # the factorial of a number of six digits or more,
    r"[!^*][^()a-z!^*]*\)+!",  # of a factorial, of a power or of a product
    r"[0-9]{1000}",  # a number of a thousand digits or more
]
_TUPLE_CHARS = "()[]"


def _sympy_parse(expr: str):
    from sympy.parsing import sympy_parser

    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(sympy_parser.standard_transformations + (sympy_parser.implicit_multiplication_application,)),
    )


def _parse_latex(expr: str) -> str:
    from pylatexenc import latex2text

    expr = expr.replace("\\tfrac", "\\frac")
    expr = expr.replace("\\dfrac", "\\frac")
    expr = expr.replace("\\frac", " \\frac")  # play nice with mixed numbers
    # Tolerant parsing repairs a missing brace, but its time doubles with each group left open
    # (\frac{ \frac{ \frac{ ... never returns), so only short answers get it.
    expr = latex2text.LatexNodes2Text().latex_to_text(expr, tolerant_parsing=len(expr) <= 64)
    expr = expr.replace("√", "sqrt")
    expr = expr.replace("π", "pi")
    expr = expr.replace("∞", "inf")
    expr = expr.replace("∪", "U")
    expr = expr.replace("·", "*")
    expr = expr.replace("×", "*")
    return expr.strip()


def _is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


def _is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+\.?/0*[1-9][0-9]*\.?$", expr))


def _str_is_int(x: str) -> bool:
    try:
        x = _strip_properly_formatted_commas(x)
        x = float(x)
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _str_to_int(x: str) -> int:
    x = x.replace(",", "")
    x = float(x)
    return int(x)


def _inject_implicit_mixed_number(step: str) -> str:
    # Preserve the mixed-number boundary before stripping whitespace; parentheses
    # keep a leading minus on the whole value: "-7 3/4" => "-(7+3/4)".
    return re.sub(r"(?<![\w.])(-?)(\d+)\s+(\d+\s*/\s*\d+)", r"\1(\2+\3)", step)


def _strip_properly_formatted_commas(expr: str) -> str:
    p1 = re.compile(r"(\d)(,)(\d\d\d)($|\D)")
    while True:
        next_expr = p1.sub("\\1\\3\\4", expr)
        if next_expr == expr:
            break
        expr = next_expr
    return expr


def _normalize(expr: Optional[str]) -> Optional[str]:
    if expr is None:
        return None
    m = re.search(r"^\\text\{(?P<text>.+?)\}$", expr)
    if m is not None:
        expr = m.group("text")
    expr = expr.replace("\\%", "%")
    expr = expr.replace("\\$", "$")
    expr = expr.replace("$", "")
    expr = expr.replace("%", "")
    expr = expr.replace(" or ", " , ")
    expr = expr.replace(" and ", " , ")
    expr = expr.replace("million", "*10^6")
    expr = expr.replace("billion", "*10^9")
    expr = expr.replace("trillion", "*10^12")
    for unit in [
        "degree",
        "cm",
        "centimeter",
        "meter",
        "mile",
        "second",
        "minute",
        "hour",
        "day",
        "week",
        "month",
        "year",
        "foot",
        "feet",
        "inch",
        "yard",
        "units",
    ]:
        # "square", "sq." and "cubic" belong to the unit: left there, "25 square cm" would read "25square".
        expr = re.sub(rf"((square|sq\.?|cubic) +)?{unit}(es)?(s)? *(\^([0-9]+|\{{[0-9]+\}}))?", "", expr)
    # "\text{cm}^2" is now "\text{}^2": left there, the unit's exponent would apply to the number.
    expr = re.sub(r"\\[a-z]+\{[\\,\s~]*\} *\^([0-9]+|\{[0-9]+\})", "", expr)
    expr = re.sub(r"\^ *\\circ", "", expr)
    expr = expr.replace("°", "")  # unicode degree symbol
    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]
    expr = re.sub(",\\\\! *", "", expr)
    if _is_float(expr) and _is_int(float(expr)):
        expr = str(int(round(float(expr))))
    if "\\" in expr:
        try:
            expr = _parse_latex(expr)
        except Exception:
            pass
    expr = re.sub("- *", "-", expr)
    expr = _inject_implicit_mixed_number(expr)
    expr = expr.replace(" ", "")
    expr = expr.replace("{", "")
    expr = expr.replace("}", "")
    expr = expr.lower()
    expr = re.sub(r"(?<=[\d)])(?:square|sq\.?|cubic)?(?:ft|in)(?:\^[23])?$", "", expr)
    if _str_is_int(expr):
        expr = str(_str_to_int(expr))
    return expr


def _count_unknown_letters_in_expr(expr: str) -> int:
    expr = expr.replace("sqrt", "").replace("frac", "")
    return len({x for x in expr if x.isalpha()})


def _should_allow_eval(expr: str) -> bool:
    if _count_unknown_letters_in_expr(expr) > 2:
        return False
    for bad_string in _BAD_SUBSTRINGS:
        if bad_string in expr:
            return False
    for bad_regex in _BAD_REGEXES:
        if re.search(bad_regex, expr) is not None:
            return False
    return True


def _are_equal_under_sympy(ground_truth_normalized: str, given_normalized: str) -> bool:
    try:
        import sympy
    except Exception:
        return False
    are_equal = False
    try:
        expr = f"({ground_truth_normalized})-({given_normalized})"
        if _should_allow_eval(expr):
            sympy_diff = _sympy_parse(expr)
            if sympy.simplify(sympy_diff) == 0:
                are_equal = True
    except Exception:
        pass
    return are_equal


def _split_tuple(expr: str):
    expr = _strip_properly_formatted_commas(expr)
    if len(expr) == 0:
        return []
    if (
        len(expr) > 2
        and expr[0] in _TUPLE_CHARS
        and expr[-1] in _TUPLE_CHARS
        and all(ch not in expr[1:-1] for ch in _TUPLE_CHARS)
    ):
        return [elem.strip() for elem in expr[1:-1].split(",")]
    return [expr]


def grade_answer(given_answer: Optional[str], ground_truth: Optional[str]) -> bool:
    """True if the normalized strings match OR sympy simplifies their difference
    to 0. Unreduced fractions and integers require an exact (non-symbolic) match."""
    if given_answer is None or ground_truth is None:
        return False

    gt_norm1 = _normalize_str(ground_truth)
    given_norm1 = _normalize_str(given_answer)
    if gt_norm1 is not None and gt_norm1 == given_norm1:
        return True

    gt_norm = _normalize(ground_truth)
    given_norm = _normalize(given_answer)
    if gt_norm is None:
        return False
    if gt_norm == given_norm:
        return True
    if given_norm is None or len(given_norm) == 0:
        return False

    gt_elems = _split_tuple(gt_norm)
    given_elems = _split_tuple(given_norm)
    if len(gt_elems) > 1 and (gt_norm[0] != given_norm[0] or gt_norm[-1] != given_norm[-1]):
        return False
    if len(gt_elems) != len(given_elems):
        return False

    is_correct = False
    for gt_elem, given_elem in zip(gt_elems, given_elems):
        if _is_frac(gt_elem) and _is_frac(given_elem):
            # unreduced fractions must match exactly (no symbolic simplification)
            is_correct = gt_elem == given_elem
        elif _str_is_int(gt_elem) != _str_is_int(given_elem):
            # an integer ground truth requires a strict (non-symbolic) match
            is_correct = False
        else:
            is_correct = _are_equal_under_sympy(gt_elem, given_elem)
        if not is_correct:
            break
    return is_correct


def normalize_answer(answer: Any) -> str:
    """Tier-1 string normalization (public, backward-compatible)."""
    return _normalize_str(str(answer)) or ""


def answers_match(prediction: Any, target: Any) -> bool:
    if prediction in (None, "") or target in (None, ""):
        return False
    return grade_answer(str(prediction), str(target))


def score_response(query: str, prompt: Any, label: Any) -> dict[str, Any]:
    target = _ground_truth_from_label(label)
    response = _strip_prompt(query, prompt)
    # Some chat templates open the reasoning block at the end of the prompt, so a response cut
    # inside its reasoning carries no <think> of its own.
    if isinstance(prompt, str) and prompt.rstrip().endswith("<think>"):
        response = "<think>" + response
    prediction = extract_answer(response)
    correct = answers_match(prediction, target)
    return {
        "reward": 1.0 if correct else 0.0,
        "prediction": prediction or "",
        "target": target or "",
        "missing_answer": 0.0 if prediction else 1.0,
        "missing_target": 0.0 if target not in (None, "") else 1.0,
    }
