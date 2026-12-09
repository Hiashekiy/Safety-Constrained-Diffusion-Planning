"""The DDPM loop must walk the scheduled timesteps, not the single training step.

The first draft paired a coarse schedule (99, 94, ...) with a sampler that always
stepped t -> t - 1, so the state and the timestep the network was told disagreed.
These tests pin the pairing without needing the 335 MB checkpoint.
"""

from __future__ import annotations

import numpy as np
import torch

from dipper import DDPMSchedule, MapSpec, plan


class RecordingSchedule(DDPMSchedule):
    """A schedule that remembers which (timestep, next timestep) pairs it saw."""

    seen = []

    def step(self, model_output, sample, timestep, prev_timestep=None, noise=None):
        RecordingSchedule.seen.append((int(timestep), int(prev_timestep)))
        return super().step(model_output, sample, timestep, prev_timestep, noise=noise)


class ZeroPolicy:
    """Minimal stand-in for the network: predicts zero noise."""

    def encode_obs(self, image, start, goal):
        return torch.zeros(1, 516)

    def predict_noise(self, sample, timestep, condition):
        return torch.zeros_like(sample)


def _run(diffusion_steps: int):
    schedule = RecordingSchedule.squaredcos_cap_v2()
    RecordingSchedule.seen = []
    plan(
        ZeroPolicy(),
        np.zeros((100, 100, 3), dtype=np.float32),
        (0.0, 0.0),
        (1.0, 1.0),
        spec=MapSpec(),
        path_steps=16,
        diffusion_steps=diffusion_steps,
        seed=0,
        schedule=schedule,
    )
    return schedule, RecordingSchedule.seen


def test_full_walk_steps_one_timestep_at_a_time():
    schedule, seen = _run(100)
    timesteps = schedule.timesteps(100).tolist()
    assert seen == [(t, t - 1) for t in timesteps[:-1]] + [(0, -1)]


def test_coarse_walk_jumps_to_the_next_scheduled_timestep():
    schedule, seen = _run(20)
    timesteps = schedule.timesteps(20).tolist()
    assert timesteps[:3] == [95, 90, 85]
    expected = [(timesteps[i], timesteps[i + 1]) for i in range(len(timesteps) - 1)]
    assert seen == expected + [(timesteps[-1], -1)]
    assert seen[0] == (95, 90)


def test_three_step_walk_also_jumps():
    schedule, seen = _run(3)
    timesteps = schedule.timesteps(3).tolist()
    assert seen == [(timesteps[i], timesteps[i + 1]) for i in range(len(timesteps) - 1)] + [(timesteps[-1], -1)]
