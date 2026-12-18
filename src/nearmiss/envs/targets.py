"""Which object is being manipulated, and where it is supposed to end up.

The dose-response axis of the scripted arm is terminal displacement *in metres*
— "how many centimetres off was the placement" — rather than the commanded
perturbation magnitude, which is in normalized action units and means nothing to
a reader. Computing it needs the (manipulated object, goal object) pair.

The first version guessed the pair from body names: first body containing
"bowl", first containing "plate". That worked on libero_spatial, but by luck
rather than by design — every spatial task has *two* black bowls,
`akita_black_bowl_1` and `_2`, and only one of them is the target. The heuristic
picked whichever MuJoCo enumerated first and happened to be right because `_1`
is declared first in the XML. Nothing checked it, and a task whose target was
`_2` would have produced a confidently wrong distance for every trajectory.

Every LIBERO task's BDDL already declares the pair, in order:

    (:obj_of_interest
      akita_black_bowl_1
      plate_1
    )

    (:goal (And (On akita_black_bowl_1 plate_1)))

so this module reads it instead of guessing. That removes the luck and is also
what makes a second suite possible: libero_object's targets are
`alphabet_soup_1` in `basket_1`, which no bowl/plate heuristic can find.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_OBJ_OF_INTEREST = re.compile(r"\(:obj_of_interest\s+(.*?)\)", re.DOTALL)
_GOAL = re.compile(r"\(:goal\s+(.*?)\)\s*\)\s*$", re.DOTALL)


def obj_of_interest(bddl_path: str | Path) -> tuple[str, str] | None:
    """The (manipulated, goal) object pair declared by a task's BDDL.

    Returns None rather than guessing when the declaration is missing or does
    not name exactly two objects — a task whose target cannot be identified
    should fall back to the boundary-multiple axis, not report a wrong distance
    in metres.
    """
    text = Path(bddl_path).read_text()
    m = _OBJ_OF_INTEREST.search(text)
    if not m:
        return None
    names = m.group(1).split()
    return (names[0], names[1]) if len(names) == 2 else None


def resolve_body(object_pos: dict[str, list[float]], name: str) -> str | None:
    """Map a BDDL object name onto a key of `LiberoHarness.object_positions()`.

    robosuite appends a suffix to the body it builds for an object
    (`akita_black_bowl_1` -> `akita_black_bowl_1_main`), so an exact match is
    tried first and a prefix match second. The prefix must be followed by a
    separator, or `plate_1` would also match `plate_11`.
    """
    if name in object_pos:
        return name
    for k in object_pos:
        if k.startswith(name) and (len(k) == len(name) or not k[len(name)].isalnum()):
            return k
    return None


def target_offset(
    object_pos: dict[str, list[float]], pair: tuple[str, str] | None
) -> float | None:
    """Horizontal distance from the manipulated object to its goal, in metres.

    Measured from the simulator, so it also demonstrates that the intervention
    moved the *object* rather than merely moving the arm — a check worth keeping,
    because early renders of this experiment suggested the opposite.

    Returns None when either body cannot be resolved, so a task with unexpected
    naming degrades to the boundary-multiple axis instead of silently reporting a
    wrong distance.
    """
    if not object_pos or pair is None:
        return None
    a, b = (resolve_body(object_pos, n) for n in pair)
    if a is None or b is None:
        return None
    pa, pb = np.asarray(object_pos[a]), np.asarray(object_pos[b])
    return float(np.linalg.norm(pa[:2] - pb[:2]))
