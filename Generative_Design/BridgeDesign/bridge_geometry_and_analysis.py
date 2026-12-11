"""Bridge geometry and structural evaluation for the teaching example.

The notebook treats this module as a black box: an 11-value design vector goes
in, and (mass, deck deflection), constraint violation, and stress utilization
come out. This is an illustrative 2D pin-jointed truss, not the video's model.
"""

from __future__ import annotations

import numpy as np


SPAN_M = 30.0
N_BAYS = 5
YOUNGS_MODULUS_PA = 200e9
STEEL_DENSITY_KG_M3 = 7850.0
YIELD_STRENGTH_PA = 250e6
MEMBER_AREA_M2 = 0.003
TOTAL_DECK_LOAD_N = 350e3
MAX_STRESS_UTILIZATION = 0.5
WEB_PATTERNS = ("/", "\\", "X", "V")


def bridge_joints_and_members(design: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Decode six upper heights and five web-pattern choices into a truss."""
    heights = np.asarray(design[:6], dtype=float)
    web_choices = np.rint(design[6:]).astype(int).clip(0, 3)
    x_positions = np.linspace(0.0, SPAN_M, N_BAYS + 1)
    deck = np.column_stack((x_positions, np.zeros(N_BAYS + 1)))
    top = np.column_stack((x_positions, heights))
    joints = np.vstack((deck, top))
    upper_start = len(deck)

    members: list[tuple[int, int]] = []
    for bay in range(N_BAYS):
        members.append((upper_start + bay, upper_start + bay + 1))
    for joint in range(N_BAYS + 1):
        members.append((joint, upper_start + joint))

    for bay, choice in enumerate(web_choices):
        bottom_left, bottom_right = bay, bay + 1
        top_left, top_right = upper_start + bay, upper_start + bay + 1
        if choice == 3:  # V bay: split the deck chord at its center.
            midpoint = len(joints)
            joints = np.vstack((joints, [0.5 * (x_positions[bay] + x_positions[bay + 1]), 0.0]))
            members.extend(((bottom_left, midpoint), (midpoint, bottom_right)))
        else:
            members.append((bottom_left, bottom_right))
        if choice in (0, 2):
            members.append((bottom_left, top_right))
        if choice in (1, 2):
            members.append((top_left, bottom_right))
        if choice == 3:
            members.extend(((top_left, midpoint), (midpoint, top_right)))
    return joints, members


def evaluate_bridge(design: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return [mass kg, max deck deflection mm], violation, utilization."""
    joints, members = bridge_joints_and_members(design)
    n_joints = len(joints)
    stiffness = np.zeros((2 * n_joints, 2 * n_joints))
    member_data = []
    mass_kg = 0.0

    for a, b in members:
        vector = joints[b] - joints[a]
        length = np.linalg.norm(vector)
        cosine, sine = vector / length
        direction = np.array([cosine, sine, -cosine, -sine])
        dof = np.array([2 * a, 2 * a + 1, 2 * b, 2 * b + 1])
        stiffness[np.ix_(dof, dof)] += (
            YOUNGS_MODULUS_PA * MEMBER_AREA_M2 / length
        ) * np.outer(direction, direction)
        member_data.append((length, cosine, sine, dof))
        mass_kg += STEEL_DENSITY_KG_M3 * MEMBER_AREA_M2 * length

    loads = np.zeros(2 * n_joints)
    for deck_joint in range(1, N_BAYS):
        loads[2 * deck_joint + 1] = -TOTAL_DECK_LOAD_N / (N_BAYS - 1)

    restrained = [0, 1, 2 * N_BAYS + 1]  # left pin; right roller
    free = np.setdiff1d(np.arange(2 * n_joints), restrained)
    displacement = np.zeros(2 * n_joints)
    try:
        displacement[free] = np.linalg.solve(
            stiffness[np.ix_(free, free)], loads[free]
        )
        axial_forces = []
        for length, cosine, sine, dof in member_data:
            axial_forces.append(
                (YOUNGS_MODULUS_PA * MEMBER_AREA_M2 / length)
                * np.dot(np.array([-cosine, -sine, cosine, sine]), displacement[dof])
            )
        utilization = max(abs(np.asarray(axial_forces))) / (
            MEMBER_AREA_M2 * YIELD_STRENGTH_PA
        )
        deck_displacement_mm = 1000 * max(
            abs(displacement[1 : 2 * (N_BAYS + 1) : 2])
        )
        if not np.isfinite(deck_displacement_mm):
            raise np.linalg.LinAlgError("nonfinite displacement")
        objectives = np.array([mass_kg, deck_displacement_mm])
        violation = max(0.0, utilization - MAX_STRESS_UTILIZATION)
        return objectives, violation, utilization
    except np.linalg.LinAlgError:
        return np.array([1e9, 1e9]), 1e9, 1e9
