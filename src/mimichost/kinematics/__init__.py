"""Neuromotor kinematics: trajectories, typing and timing primitives."""

from __future__ import annotations

from mimichost.kinematics.keyboard import KeyboardModel, KeyEvent, TypingResult, TypoRecord
from mimichost.kinematics.minjerk import (
    PositionProfile,
    minimum_jerk_position,
    minimum_jerk_velocity,
    plan_trajectory,
)
from mimichost.kinematics.pointer import MouseEvent, PointerModel, PointingResult
from mimichost.kinematics.tremor import PinkNoise, TremorModel
from mimichost.kinematics.windmouse import WindMouseParams, windmouse_path

__all__ = [
    "KeyEvent",
    "KeyboardModel",
    "MouseEvent",
    "PinkNoise",
    "PointerModel",
    "PointingResult",
    "PositionProfile",
    "TremorModel",
    "TypingResult",
    "TypoRecord",
    "WindMouseParams",
    "minimum_jerk_position",
    "minimum_jerk_velocity",
    "plan_trajectory",
    "windmouse_path",
]
