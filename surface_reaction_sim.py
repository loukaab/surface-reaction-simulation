"""Interactive Langmuir-Hinshelwood surface reaction simulation.

Mechanism:
    A + * <-> A*
    A*    -> B*
    B*    -> B + *

The stochastic model is intentionally particle based: free A/B particles
diffuse through a 2-D box, react with discrete sites on circular catalysts,
and free particles are added/removed as adsorption/desorption events occur.

Run:
    python surface_reaction_sim.py

Controls:
    Space        play/pause
    R            reset with the current reset-time sliders
    F or F11     toggle fullscreen
    Left drag    pan camera when not over controls
    Mouse wheel  zoom camera when not over controls
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Callable

# Agg renders matplotlib figures to memory buffers, which pygame can display as
# ordinary surfaces. This keeps the app as one responsive pygame window.
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pygame
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


SPECIES_A = np.uint8(0)
SPECIES_B = np.uint8(1)

SITE_EMPTY = np.uint8(0)
SITE_A = np.uint8(1)
SITE_B = np.uint8(2)


@dataclass
class KineticParameters:
    """First-order and collision-conditioned rate constants in 1/s."""

    k_ads: float = 9.0
    k_des_a: float = 0.20
    k_rxn: float = 0.70
    k_des_b: float = 0.45


@dataclass
class SimulationConfig:
    """Geometry and numerical settings for the stochastic model."""

    world_width: float = 2600.0
    world_height: float = 1700.0
    catalyst_radius: float = 125.0
    num_sites: int = 128
    catalyst_count: int = 1
    initial_a: int = 2500
    diffusion: float = 6200.0
    particle_radius: float = 2.4
    site_radius: float = 4.4
    capture_width: float = 13.0
    record_interval: float = 0.12


class DeterministicLHModel:
    """Mean-field Langmuir-Hinshelwood count model for the overlay curves.

    The collision simulation requires particles to be physically near the
    catalysts before k_ads can fire. The deterministic overlay uses the same
    intrinsic k_ads multiplied by a geometric encounter fraction. That gives a
    fair mean-field comparison without doing an expensive deterministic
    diffusion solve around the particle.
    """

    def __init__(self, config: SimulationConfig, params: KineticParameters) -> None:
        self.config = config
        self.params = params
        self.site_count = float(config.num_sites * config.catalyst_count)
        self.accessible_area = (
            config.world_width * config.world_height
            - config.catalyst_count * math.pi * config.catalyst_radius * config.catalyst_radius
        )
        annulus_outer = config.catalyst_radius + config.capture_width
        self.capture_area = config.catalyst_count * math.pi * (
            annulus_outer * annulus_outer - config.catalyst_radius**2
        )
        self.encounter_fraction = min(0.25, max(1.0e-6, self.capture_area / self.accessible_area))
        self.y = np.zeros(4, dtype=np.float64)

    def reset(self, initial_a: int) -> None:
        # y = [free A, adsorbed A, adsorbed B, free B]
        self.y[:] = (float(initial_a), 0.0, 0.0, 0.0)

    def _rhs(self, y: np.ndarray, params: KineticParameters) -> np.ndarray:
        free_a, ads_a, ads_b, free_b = np.maximum(y, 0.0)
        vacant = max(0.0, self.site_count - ads_a - ads_b)
        theta_v = vacant / self.site_count

        r_ads = params.k_ads * self.encounter_fraction * free_a * theta_v
        r_des_a = params.k_des_a * ads_a
        r_rxn = params.k_rxn * ads_a
        r_des_b = params.k_des_b * ads_b

        return np.array(
            [
                -r_ads + r_des_a,
                r_ads - r_des_a - r_rxn,
                r_rxn - r_des_b,
                r_des_b,
            ],
            dtype=np.float64,
        )

    def step(self, dt: float, params: KineticParameters) -> None:
        """Advance the ODE with RK4 and light physical clamping."""

        y0 = self.y
        k1 = self._rhs(y0, params)
        k2 = self._rhs(y0 + 0.5 * dt * k1, params)
        k3 = self._rhs(y0 + 0.5 * dt * k2, params)
        k4 = self._rhs(y0 + dt * k3, params)
        self.y = y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self._clamp_state()

    def _clamp_state(self) -> None:
        self.y = np.maximum(self.y, 0.0)
        ads_total = self.y[1] + self.y[2]
        if ads_total > self.site_count:
            scale = self.site_count / ads_total
            self.y[1] *= scale
            self.y[2] *= scale

    @property
    def free_a(self) -> float:
        return float(self.y[0])

    @property
    def free_b(self) -> float:
        return float(self.y[3])


class DataRecorder:
    """Stores stochastic counts and deterministic overlay values."""

    def __init__(self, max_points: int = 2400) -> None:
        self.max_points = max_points
        self.clear()

    def clear(self) -> None:
        self.times: list[float] = []
        self.free_a: list[int] = []
        self.free_b: list[int] = []
        self.det_a: list[float] = []
        self.det_b: list[float] = []

    def append(self, time_s: float, free_a: int, free_b: int, det_a: float, det_b: float) -> None:
        self.times.append(time_s)
        self.free_a.append(free_a)
        self.free_b.append(free_b)
        self.det_a.append(det_a)
        self.det_b.append(det_b)

        if len(self.times) > self.max_points:
            drop = len(self.times) - self.max_points
            del self.times[:drop]
            del self.free_a[:drop]
            del self.free_b[:drop]
            del self.det_a[:drop]
            del self.det_b[:drop]


def catalyst_layout(config: SimulationConfig, count: int) -> np.ndarray:
    """Return well-separated catalyst centers for a rectangular reactor.

    The layout uses equal-margin grid spacing inside a safe rectangle. That
    keeps catalyst particles away from walls while distributing them through
    the free volume; special cases preserve the intuitive one-center and
    two-side-by-side arrangements.
    """

    count = max(1, int(count))
    clearance = config.catalyst_radius + config.capture_width + 6.0 * config.particle_radius
    safe_x = max(config.catalyst_radius, config.world_width * 0.5 - clearance)
    safe_y = max(config.catalyst_radius, config.world_height * 0.5 - clearance)

    if count == 1:
        return np.array([[0.0, 0.0]], dtype=np.float32)
    if count == 2:
        return np.array([[-safe_x * 0.5, 0.0], [safe_x * 0.5, 0.0]], dtype=np.float32)

    rows, cols = _balanced_grid_shape(count, safe_x, safe_y)
    dx = 2.0 * safe_x / cols
    dy = 2.0 * safe_y / rows
    xs = np.linspace(-safe_x + 0.5 * dx, safe_x - 0.5 * dx, cols)
    ys = np.linspace(-safe_y + 0.5 * dy, safe_y - 0.5 * dy, rows)
    candidates = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)

    if len(candidates) == count:
        return candidates
    return _select_spread_subset(candidates, count)


def _balanced_grid_shape(count: int, safe_x: float, safe_y: float) -> tuple[int, int]:
    """Choose a row/column grid that maximizes nearest-neighbor spacing."""

    best_rows = 1
    best_cols = count
    best_score = -1.0
    best_unused = count
    for rows in range(1, count + 1):
        cols = int(math.ceil(count / rows))
        dx = 2.0 * safe_x / cols
        dy = 2.0 * safe_y / rows
        score = min(dx, dy)
        unused = rows * cols - count
        if score > best_score + 1.0e-9 or (abs(score - best_score) <= 1.0e-9 and unused < best_unused):
            best_score = score
            best_unused = unused
            best_rows = rows
            best_cols = cols
    return best_rows, best_cols


def _select_spread_subset(candidates: np.ndarray, count: int) -> np.ndarray:
    """Greedy maximin subset for partially filled catalyst grids."""

    selected_indices: list[int] = []
    remaining = set(range(len(candidates)))

    first = int(np.argmin(np.einsum("ij,ij->i", candidates, candidates)))
    selected_indices.append(first)
    remaining.remove(first)

    while len(selected_indices) < count:
        selected = candidates[selected_indices]
        best_idx = -1
        best_score = -1.0
        best_tie = 0.0
        for idx in remaining:
            delta = selected - candidates[idx]
            nearest = float(np.sqrt(np.min(np.einsum("ij,ij->i", delta, delta))))
            # Prefer a nearly centered ensemble when spacing is tied.
            centroid = np.mean(np.vstack((selected, candidates[idx])), axis=0)
            tie = -float(np.dot(centroid, centroid))
            if nearest > best_score + 1.0e-9 or (abs(nearest - best_score) <= 1.0e-9 and tie > best_tie):
                best_idx = idx
                best_score = nearest
                best_tie = tie
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return candidates[selected_indices]


class SurfaceReactionSimulation:
    """Vectorized stochastic particle/site simulation."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        params: KineticParameters | None = None,
        seed: int | None = None,
    ) -> None:
        self.config = config or SimulationConfig()
        self.params = params or KineticParameters()
        self.rng = np.random.default_rng(seed)

        self.angles = np.empty(0, dtype=np.float32)
        self.site_dirs = np.empty((0, 2), dtype=np.float32)
        self.site_positions = np.empty((0, 2), dtype=np.float32)
        self.site_catalyst_indices = np.empty(0, dtype=np.int32)
        self.catalyst_centers = np.empty((0, 2), dtype=np.float32)
        self.site_states = np.empty(0, dtype=np.uint8)

        self.positions = np.empty((0, 2), dtype=np.float32)
        self.species = np.empty(0, dtype=np.uint8)
        self.time_s = 0.0
        self.last_record_time = -1.0
        self.history = DataRecorder()
        self.det_model = DeterministicLHModel(self.config, self.params)
        self._build_catalyst_geometry(self.config.catalyst_count)

        self.reset(self.config.initial_a)

    def _build_catalyst_geometry(self, catalyst_count: int) -> None:
        self.config.catalyst_count = max(1, int(catalyst_count))
        self.catalyst_centers = catalyst_layout(self.config, self.config.catalyst_count)

        base_angles = np.linspace(0.0, 2.0 * math.pi, self.config.num_sites, endpoint=False)
        base_dirs = np.column_stack((np.cos(base_angles), np.sin(base_angles))).astype(np.float32)
        self.angles = np.tile(base_angles.astype(np.float32), self.config.catalyst_count)
        self.site_dirs = np.tile(base_dirs, (self.config.catalyst_count, 1))
        self.site_catalyst_indices = np.repeat(
            np.arange(self.config.catalyst_count, dtype=np.int32),
            self.config.num_sites,
        )
        self.site_positions = (
            self.catalyst_centers[self.site_catalyst_indices]
            + self.site_dirs * self.config.catalyst_radius
        ).astype(np.float32)
        self.site_states = np.zeros(len(self.site_positions), dtype=np.uint8)
        self.det_model = DeterministicLHModel(self.config, self.params)

    def reset(self, initial_a: int | None = None, catalyst_count: int | None = None) -> None:
        if initial_a is not None:
            self.config.initial_a = int(initial_a)
        if catalyst_count is not None:
            self._build_catalyst_geometry(catalyst_count)

        self.time_s = 0.0
        self.last_record_time = -1.0
        self.site_states.fill(SITE_EMPTY)
        self.positions = self._random_free_positions(self.config.initial_a)
        self.species = np.full(self.config.initial_a, SPECIES_A, dtype=np.uint8)
        self.det_model.reset(self.config.initial_a)
        self.history.clear()
        self._record_sample(force=True)

    def _random_free_positions(self, count: int) -> np.ndarray:
        """Uniformly initialize particles outside every catalyst disk."""

        if count <= 0:
            return np.empty((0, 2), dtype=np.float32)

        half_w = self.config.world_width * 0.5
        half_h = self.config.world_height * 0.5
        exclusion = self.config.catalyst_radius + self.config.capture_width + 2.0 * self.config.particle_radius
        exclusion2 = exclusion * exclusion
        accepted: list[np.ndarray] = []
        needed = count

        # Rejection sampling is cheap because the catalysts occupy a small
        # fraction of the rectangular world, even at the high UI counts.
        while needed > 0:
            batch = max(needed * 2, 1024)
            samples = self.rng.uniform((-half_w, -half_h), (half_w, half_h), size=(batch, 2))
            nearest = self._nearest_catalyst_distance2(samples)
            keep = nearest > exclusion2
            selected = samples[keep][:needed].astype(np.float32)
            accepted.append(selected)
            needed -= len(selected)

        return np.vstack(accepted)

    def _nearest_catalyst(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return nearest catalyst index, local vector, and squared distance."""

        local = positions[:, None, :] - self.catalyst_centers[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", local, local)
        nearest_indices = np.argmin(dist2, axis=1)
        nearest_local = local[np.arange(len(positions)), nearest_indices]
        nearest_dist2 = dist2[np.arange(len(positions)), nearest_indices]
        return nearest_indices.astype(np.int32), nearest_local, nearest_dist2

    def _nearest_catalyst_distance2(self, positions: np.ndarray) -> np.ndarray:
        _, _, dist2 = self._nearest_catalyst(positions.astype(np.float32, copy=False))
        return dist2

    def counts(self) -> tuple[int, int, int, int, int]:
        free_a = int(np.count_nonzero(self.species == SPECIES_A))
        free_b = int(np.count_nonzero(self.species == SPECIES_B))
        ads_a = int(np.count_nonzero(self.site_states == SITE_A))
        ads_b = int(np.count_nonzero(self.site_states == SITE_B))
        vacant = int(np.count_nonzero(self.site_states == SITE_EMPTY))
        return free_a, free_b, ads_a, ads_b, vacant

    def step(self, dt: float) -> None:
        """Advance one stochastic time step."""

        self._surface_events(dt)
        self._brownian_move(dt)
        self._adsorption_events(dt)
        self.det_model.step(dt, self.params)
        self.time_s += dt
        self._record_sample()

    def _surface_events(self, dt: float) -> None:
        """Desorption and A* -> B* conversion on occupied sites."""

        if not np.any(self.site_states):
            return

        new_positions: list[np.ndarray] = []
        new_species: list[np.ndarray] = []

        a_sites = np.flatnonzero(self.site_states == SITE_A)
        if len(a_sites):
            p_des_a = probability_per_step(self.params.k_des_a, dt)
            desorb_draw = self.rng.random(len(a_sites)) < p_des_a
            desorb_sites = a_sites[desorb_draw]
            if len(desorb_sites):
                self.site_states[desorb_sites] = SITE_EMPTY
                new_positions.append(self._desorption_positions(desorb_sites))
                new_species.append(np.full(len(desorb_sites), SPECIES_A, dtype=np.uint8))

            remaining_a = a_sites[~desorb_draw]
            if len(remaining_a):
                p_rxn = probability_per_step(self.params.k_rxn, dt)
                rxn_sites = remaining_a[self.rng.random(len(remaining_a)) < p_rxn]
                self.site_states[rxn_sites] = SITE_B

        b_sites = np.flatnonzero(self.site_states == SITE_B)
        if len(b_sites):
            p_des_b = probability_per_step(self.params.k_des_b, dt)
            desorb_sites = b_sites[self.rng.random(len(b_sites)) < p_des_b]
            if len(desorb_sites):
                self.site_states[desorb_sites] = SITE_EMPTY
                new_positions.append(self._desorption_positions(desorb_sites))
                new_species.append(np.full(len(desorb_sites), SPECIES_B, dtype=np.uint8))

        if new_positions:
            self._append_free_particles(np.vstack(new_positions), np.concatenate(new_species))

    def _desorption_positions(self, site_indices: np.ndarray) -> np.ndarray:
        """Place desorbed particles just outside their former sites."""

        dirs = self.site_dirs[site_indices].astype(np.float32)
        centers = self.catalyst_centers[self.site_catalyst_indices[site_indices]]
        tangents = np.column_stack((-dirs[:, 1], dirs[:, 0])).astype(np.float32)
        outward = self.config.catalyst_radius + self.config.capture_width + 3.0 * self.config.particle_radius
        jitter_t = self.rng.normal(0.0, self.config.site_radius * 0.55, size=(len(site_indices), 1)).astype(np.float32)
        jitter_r = self.rng.uniform(0.0, self.config.capture_width * 0.35, size=(len(site_indices), 1)).astype(np.float32)
        return centers + dirs * (outward + jitter_r) + tangents * jitter_t

    def _append_free_particles(self, positions: np.ndarray, species: np.ndarray) -> None:
        if len(positions) == 0:
            return
        self.positions = np.vstack((self.positions, positions.astype(np.float32, copy=False)))
        self.species = np.concatenate((self.species, species.astype(np.uint8, copy=False)))

    def _brownian_move(self, dt: float) -> None:
        """Vectorized Brownian step with reflective world/catalyst boundaries."""

        count = len(self.positions)
        if count == 0:
            return

        sigma = math.sqrt(2.0 * self.config.diffusion * dt)
        self.positions += self.rng.normal(0.0, sigma, size=self.positions.shape).astype(np.float32)
        self._reflect_world_bounds()
        self._reflect_catalyst_core()

    def _reflect_world_bounds(self) -> None:
        half_w = self.config.world_width * 0.5
        half_h = self.config.world_height * 0.5
        bounds = ((-half_w, half_w), (-half_h, half_h))

        for axis, (low, high) in enumerate(bounds):
            below = self.positions[:, axis] < low
            above = self.positions[:, axis] > high
            self.positions[below, axis] = 2.0 * low - self.positions[below, axis]
            self.positions[above, axis] = 2.0 * high - self.positions[above, axis]
            np.clip(self.positions[:, axis], low, high, out=self.positions[:, axis])

    def _reflect_catalyst_core(self) -> None:
        min_r = self.config.catalyst_radius + self.config.particle_radius
        catalyst_indices, local_positions, r2 = self._nearest_catalyst(self.positions)
        inside = r2 < min_r * min_r
        if not np.any(inside):
            return

        inside_positions = local_positions[inside]
        dist = np.sqrt(np.maximum(np.einsum("ij,ij->i", inside_positions, inside_positions), 1.0e-12))
        dirs = inside_positions / dist[:, None]

        # Rarely, a particle may land numerically at the exact center. Give it
        # a random outward normal rather than dividing by a nearly zero vector.
        near_zero = dist < 1.0e-6
        if np.any(near_zero):
            angles = self.rng.uniform(0.0, 2.0 * math.pi, size=np.count_nonzero(near_zero))
            dirs[near_zero] = np.column_stack((np.cos(angles), np.sin(angles)))

        centers = self.catalyst_centers[catalyst_indices[inside]]
        self.positions[inside] = centers + dirs * min_r

    def _adsorption_events(self, dt: float) -> None:
        """Adsorb free A particles that collide with vacant surface sites.

        Optimization note: instead of checking every A against every site, only
        particles in a catalyst capture annulus are considered. The nearest
        catalyst and local polar angle map directly to one surface site.
        """

        if len(self.positions) == 0 or not np.any(self.site_states == SITE_EMPTY):
            return

        free_a_mask = self.species == SPECIES_A
        if not np.any(free_a_mask):
            return

        a_indices = np.flatnonzero(free_a_mask)
        a_pos = self.positions[a_indices]
        catalyst_indices, local_pos, r2 = self._nearest_catalyst(a_pos)
        capture_r = self.config.catalyst_radius + self.config.capture_width + self.config.particle_radius
        near = r2 <= capture_r * capture_r
        if not np.any(near):
            return

        near_particle_indices = a_indices[near]
        near_local_pos = local_pos[near]
        near_catalyst_indices = catalyst_indices[near]
        angles = np.mod(np.arctan2(near_local_pos[:, 1], near_local_pos[:, 0]), 2.0 * math.pi)
        local_site_indices = np.rint(angles / (2.0 * math.pi) * self.config.num_sites).astype(np.int32)
        local_site_indices %= self.config.num_sites
        site_indices = near_catalyst_indices * self.config.num_sites + local_site_indices

        site_pos = self.site_positions[site_indices]
        delta = a_pos[near] - site_pos
        site_hit_r = self.config.capture_width + self.config.particle_radius
        close = np.einsum("ij,ij->i", delta, delta) <= site_hit_r * site_hit_r
        vacant = self.site_states[site_indices] == SITE_EMPTY
        candidates = np.flatnonzero(close & vacant)
        if len(candidates) == 0:
            return

        p_ads = probability_per_step(self.params.k_ads, dt)
        accepted = candidates[self.rng.random(len(candidates)) < p_ads]
        if len(accepted) == 0:
            return

        # Multiple particles can aim at the same site in one tick. Randomize
        # accepted candidates and let the first successful particle take it.
        self.rng.shuffle(accepted)
        remove_mask = np.zeros(len(self.positions), dtype=bool)
        for candidate in accepted:
            site_idx = int(site_indices[candidate])
            if self.site_states[site_idx] == SITE_EMPTY:
                self.site_states[site_idx] = SITE_A
                remove_mask[int(near_particle_indices[candidate])] = True

        if np.any(remove_mask):
            keep = ~remove_mask
            self.positions = self.positions[keep]
            self.species = self.species[keep]

    def _record_sample(self, force: bool = False) -> None:
        if not force and self.time_s - self.last_record_time < self.config.record_interval:
            return
        free_a, free_b, _, _, _ = self.counts()
        self.history.append(self.time_s, free_a, free_b, self.det_model.free_a, self.det_model.free_b)
        self.last_record_time = self.time_s


def probability_per_step(rate_per_second: float, dt: float) -> float:
    """Convert a continuous first-order rate to an event probability."""

    if rate_per_second <= 0.0 or dt <= 0.0:
        return 0.0
    return 1.0 - math.exp(-rate_per_second * dt)


class Camera:
    """Pan/zoom transform between world and screen coordinates."""

    def __init__(self) -> None:
        self.center = pygame.Vector2(0.0, 0.0)
        self.zoom = 0.55
        self.min_zoom = 0.15
        self.max_zoom = 5.0

    def world_to_screen(self, pos: tuple[float, float] | np.ndarray, screen_size: tuple[int, int]) -> pygame.Vector2:
        center = pygame.Vector2(screen_size[0] * 0.5, screen_size[1] * 0.5)
        p = pygame.Vector2(float(pos[0]), float(pos[1]))
        return (p - self.center) * self.zoom + center

    def world_to_screen_array(self, positions: np.ndarray, screen_size: tuple[int, int]) -> np.ndarray:
        screen_center = np.array((screen_size[0] * 0.5, screen_size[1] * 0.5), dtype=np.float32)
        return (positions - np.array((self.center.x, self.center.y), dtype=np.float32)) * self.zoom + screen_center

    def screen_to_world(self, pos: tuple[int, int], screen_size: tuple[int, int]) -> pygame.Vector2:
        screen_center = pygame.Vector2(screen_size[0] * 0.5, screen_size[1] * 0.5)
        return (pygame.Vector2(pos) - screen_center) / self.zoom + self.center

    def pan_pixels(self, rel: tuple[int, int]) -> None:
        self.center -= pygame.Vector2(rel) / self.zoom

    def zoom_at(self, mouse_pos: tuple[int, int], wheel_y: int, screen_size: tuple[int, int]) -> None:
        before = self.screen_to_world(mouse_pos, screen_size)
        factor = 1.12**wheel_y
        self.zoom = max(self.min_zoom, min(self.max_zoom, self.zoom * factor))
        after = self.screen_to_world(mouse_pos, screen_size)
        self.center += before - after


class Button:
    """Small immediate-mode pygame button."""

    def __init__(self, rect: pygame.Rect, label: str, callback: Callable[[], None]) -> None:
        self.rect = rect
        self.label = label
        self.callback = callback

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self.callback()
            return True
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font, active: bool = True) -> None:
        mouse = pygame.mouse.get_pos()
        base = (48, 58, 68) if active else (34, 39, 46)
        hover = (64, 76, 88)
        color = hover if active and self.rect.collidepoint(mouse) else base
        pygame.draw.rect(surface, color, self.rect, border_radius=6)
        pygame.draw.rect(surface, (120, 135, 148), self.rect, 1, border_radius=6)
        text = font.render(self.label, True, (235, 240, 244) if active else (145, 153, 160))
        surface.blit(text, text.get_rect(center=self.rect.center))


class Slider:
    """Continuous or integer slider for simulation parameters."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        min_value: float,
        max_value: float,
        value: float,
        callback: Callable[[float], None],
        *,
        integer: bool = False,
        precision: int = 2,
    ) -> None:
        self.rect = rect
        self.label = label
        self.min_value = min_value
        self.max_value = max_value
        self.value = value
        self.callback = callback
        self.integer = integer
        self.precision = precision
        self.dragging = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self.dragging = True
            self._set_from_x(event.pos[0])
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.dragging:
            self.dragging = False
            return True
        if event.type == pygame.MOUSEMOTION and self.dragging:
            self._set_from_x(event.pos[0])
            return True
        return False

    def _set_from_x(self, x: int) -> None:
        t = (x - self.rect.left) / max(1, self.rect.width)
        t = max(0.0, min(1.0, t))
        value = self.min_value + t * (self.max_value - self.min_value)
        if self.integer:
            value = int(round(value))
        self.value = value
        self.callback(value)

    def draw(self, surface: pygame.Surface, label_font: pygame.font.Font, value_font: pygame.font.Font) -> None:
        label_rect = pygame.Rect(self.rect.left, self.rect.top - 18, self.rect.width, 18)
        value_text = f"{int(self.value)}" if self.integer else f"{self.value:.{self.precision}f}"
        label_surface = label_font.render(self.label, True, (214, 220, 226))
        value_surface = value_font.render(value_text, True, (164, 214, 208))
        surface.blit(label_surface, label_rect.topleft)
        surface.blit(value_surface, value_surface.get_rect(topright=label_rect.topright))

        track_y = self.rect.centery
        pygame.draw.line(surface, (72, 84, 96), (self.rect.left, track_y), (self.rect.right, track_y), 5)
        t = (float(self.value) - self.min_value) / (self.max_value - self.min_value)
        fill_x = int(self.rect.left + t * self.rect.width)
        pygame.draw.line(surface, (76, 175, 165), (self.rect.left, track_y), (fill_x, track_y), 5)
        knob_rect = pygame.Rect(0, 0, 14, 20)
        knob_rect.center = (fill_x, track_y)
        pygame.draw.rect(surface, (232, 238, 242), knob_rect, border_radius=5)
        pygame.draw.rect(surface, (38, 44, 50), knob_rect, 1, border_radius=5)


class ControlPanel:
    """Pygame controls for kinetic parameters and runtime commands."""

    def __init__(self, app: "CatalysisApp") -> None:
        self.app = app
        self.width = 314
        self.margin = 14
        self.buttons: list[Button] = []
        self.sliders: list[Slider] = []
        self._build_controls()

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect(0, 0, self.width, self.app.screen.get_height())

    def _build_controls(self) -> None:
        def set_speed(value: float) -> None:
            self.app.steps_per_second = max(1, int(value))

        def set_initial_a(value: float) -> None:
            self.app.sim.config.initial_a = int(value)

        def set_catalyst_count(value: float) -> None:
            self.app.pending_catalyst_count = max(1, int(value))

        def set_k_ads(value: float) -> None:
            self.app.sim.params.k_ads = float(value)

        def set_k_des_a(value: float) -> None:
            self.app.sim.params.k_des_a = float(value)

        def set_k_rxn(value: float) -> None:
            self.app.sim.params.k_rxn = float(value)

        def set_k_des_b(value: float) -> None:
            self.app.sim.params.k_des_b = float(value)

        x = self.margin
        y = 150
        w = self.width - 2 * self.margin
        gap = 49
        self.sliders = [
            Slider(pygame.Rect(x, y + 0 * gap, w, 28), "Steps per second", 1, 300, self.app.steps_per_second, set_speed, integer=True),
            Slider(pygame.Rect(x, y + 1 * gap, w, 28), "Initial A on reset", 100, 10000, self.app.sim.config.initial_a, set_initial_a, integer=True),
            Slider(pygame.Rect(x, y + 2 * gap, w, 28), "Catalysts on reset", 1, 16, self.app.pending_catalyst_count, set_catalyst_count, integer=True),
            Slider(pygame.Rect(x, y + 3 * gap, w, 28), "k_ads", 0.0, 25.0, self.app.sim.params.k_ads, set_k_ads, precision=2),
            Slider(pygame.Rect(x, y + 4 * gap, w, 28), "k_-ads", 0.0, 3.0, self.app.sim.params.k_des_a, set_k_des_a, precision=3),
            Slider(pygame.Rect(x, y + 5 * gap, w, 28), "k_rxn", 0.0, 4.0, self.app.sim.params.k_rxn, set_k_rxn, precision=3),
            Slider(pygame.Rect(x, y + 6 * gap, w, 28), "k_des_B", 0.0, 4.0, self.app.sim.params.k_des_b, set_k_des_b, precision=3),
        ]
        self.buttons = [
            Button(pygame.Rect(x, 96, 86, 34), "Pause", self.app.toggle_pause),
            Button(pygame.Rect(x + 96, 96, 86, 34), "Reset", self.app.reset_simulation),
            Button(pygame.Rect(x + 192, 96, 94, 34), "Full", self.app.toggle_fullscreen),
        ]

    def wants_mouse(self, pos: tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos)

    def handle_event(self, event: pygame.event.Event) -> bool:
        for button in self.buttons:
            if button.handle_event(event):
                return True
        for slider in self.sliders:
            if slider.handle_event(event):
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        panel = self.rect
        pygame.draw.rect(surface, (25, 29, 34), panel)
        pygame.draw.line(surface, (70, 79, 88), (panel.right, 0), (panel.right, panel.height), 1)

        title = self.app.font_title.render("LH Catalysis", True, (241, 244, 247))
        subtitle = self.app.font_small.render("A <-> A* -> B* -> B", True, (171, 181, 190))
        surface.blit(title, (self.margin, 18))
        surface.blit(subtitle, (self.margin, 52))

        self.buttons[0].label = "Play" if self.app.paused else "Pause"
        for button in self.buttons:
            button.draw(surface, self.app.font_ui)

        for slider in self.sliders:
            slider.draw(surface, self.app.font_small, self.app.font_small)

        self._draw_status(surface)

    def _draw_status(self, surface: pygame.Surface) -> None:
        free_a, free_b, ads_a, ads_b, vacant = self.app.sim.counts()
        active_catalysts = self.app.sim.config.catalyst_count
        pending_catalysts = self.app.pending_catalyst_count
        catalyst_value = (
            f"{active_catalysts}"
            if active_catalysts == pending_catalysts
            else f"{active_catalysts} -> {pending_catalysts}"
        )
        stats = [
            ("free A", f"{free_a}"),
            ("free B", f"{free_b}"),
            ("A*", f"{ads_a}"),
            ("B*", f"{ads_b}"),
            ("vacant", f"{vacant}"),
            ("catalysts", catalyst_value),
            ("time", f"{self.app.sim.time_s:7.2f} s"),
            ("zoom", f"{self.app.camera.zoom:5.2f}x"),
        ]
        x = self.margin
        y = 522
        row_h = 23
        for i, (label, value) in enumerate(stats):
            top = y + i * row_h
            label_s = self.app.font_small.render(label, True, (177, 186, 195))
            value_s = self.app.font_small.render(value, True, (235, 240, 244))
            surface.blit(label_s, (x, top))
            surface.blit(value_s, value_s.get_rect(topright=(self.width - self.margin, top)))

        hint_lines = [
            "Drag open space to pan",
            "Wheel zooms at cursor",
            "R applies reset-only sliders",
        ]
        hint_y = max(y + len(stats) * row_h + 22, surface.get_height() - 92)
        for i, line in enumerate(hint_lines):
            hint = self.app.font_small.render(line, True, (132, 143, 153))
            surface.blit(hint, (x, hint_y + i * 20))


class MatplotlibPlotter:
    """Renders live stochastic counts and deterministic curves to pygame."""

    def __init__(self, width: int = 520, height: int = 310) -> None:
        self.width = width
        self.height = height
        self.fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor=(0.10, 0.12, 0.14))
        self.canvas = FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.surface: pygame.Surface | None = None
        self.last_rendered_points = -1
        self.last_render_time = -1.0

    def render(self, history: DataRecorder, force: bool = False) -> pygame.Surface:
        point_count = len(history.times)
        now = pygame.time.get_ticks() / 1000.0 if pygame.get_init() else 0.0
        if (
            self.surface is not None
            and not force
            and point_count == self.last_rendered_points
            and now - self.last_render_time < 0.25
        ):
            return self.surface

        self.ax.clear()
        self.fig.subplots_adjust(left=0.13, right=0.97, bottom=0.17, top=0.90)
        self.ax.set_facecolor((0.13, 0.15, 0.17))
        self.ax.grid(color=(0.35, 0.39, 0.43), alpha=0.35, linewidth=0.7)

        if history.times:
            t = np.array(history.times)
            free_a = np.array(history.free_a)
            free_b = np.array(history.free_b)
            det_a = np.array(history.det_a)
            det_b = np.array(history.det_b)

            self.ax.plot(t, free_a, color="#f2a84b", linewidth=1.4, alpha=0.85, label="stochastic A")
            self.ax.plot(t, free_b, color="#4fc3b7", linewidth=1.4, alpha=0.85, label="stochastic B")
            self.ax.plot(t, det_a, color="#ffd08a", linewidth=2.0, linestyle="--", label="ODE A")
            self.ax.plot(t, det_b, color="#8ee7df", linewidth=2.0, linestyle="--", label="ODE B")
            if len(t) > 1:
                self.ax.set_xlim(float(t[0]), max(float(t[-1]), 1.0))

        self.ax.set_title("Free species counts", color="#edf2f5", fontsize=10, pad=8)
        self.ax.set_xlabel("simulation time (s)", color="#d7dee5", fontsize=9)
        self.ax.set_ylabel("particles", color="#d7dee5", fontsize=9)
        self.ax.tick_params(colors="#c9d2d9", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color("#77838f")
        legend = self.ax.legend(loc="upper right", fontsize=7, framealpha=0.55)
        if legend:
            legend.get_frame().set_facecolor("#1b2026")
            legend.get_frame().set_edgecolor("#55606b")
            for text in legend.get_texts():
                text.set_color("#edf2f5")

        self.canvas.draw()
        rgba = self.canvas.buffer_rgba()
        size = self.canvas.get_width_height()
        self.surface = pygame.image.frombuffer(rgba, size, "RGBA").convert_alpha().copy()
        self.last_rendered_points = point_count
        self.last_render_time = now
        return self.surface


class SimulationRenderer:
    """Draws the world, catalyst, sites, and free particles."""

    def __init__(self, app: "CatalysisApp") -> None:
        self.app = app

    def draw(self) -> None:
        screen = self.app.screen
        sim = self.app.sim
        camera = self.app.camera
        screen_size = screen.get_size()

        screen.fill((18, 21, 25))
        self._draw_world_bounds(screen, sim, camera, screen_size)
        self._draw_particles(screen, sim, camera, screen_size)
        self._draw_catalyst(screen, sim, camera, screen_size)
        self._draw_site_legend(screen)

    def _draw_world_bounds(
        self,
        screen: pygame.Surface,
        sim: SurfaceReactionSimulation,
        camera: Camera,
        screen_size: tuple[int, int],
    ) -> None:
        half_w = sim.config.world_width * 0.5
        half_h = sim.config.world_height * 0.5
        corners = [
            camera.world_to_screen((-half_w, -half_h), screen_size),
            camera.world_to_screen((half_w, -half_h), screen_size),
            camera.world_to_screen((half_w, half_h), screen_size),
            camera.world_to_screen((-half_w, half_h), screen_size),
        ]
        pygame.draw.polygon(screen, (38, 43, 49), corners, width=2)

        # Light grid helps the camera movement read without drawing too much.
        if camera.zoom > 0.25:
            spacing = 200
            x0 = int(-half_w // spacing) * spacing
            x1 = int(half_w // spacing + 1) * spacing
            y0 = int(-half_h // spacing) * spacing
            y1 = int(half_h // spacing + 1) * spacing
            for x in range(x0, x1 + 1, spacing):
                a = camera.world_to_screen((x, -half_h), screen_size)
                b = camera.world_to_screen((x, half_h), screen_size)
                pygame.draw.line(screen, (26, 30, 35), a, b, 1)
            for y in range(y0, y1 + 1, spacing):
                a = camera.world_to_screen((-half_w, y), screen_size)
                b = camera.world_to_screen((half_w, y), screen_size)
                pygame.draw.line(screen, (26, 30, 35), a, b, 1)

    def _draw_catalyst(
        self,
        screen: pygame.Surface,
        sim: SurfaceReactionSimulation,
        camera: Camera,
        screen_size: tuple[int, int],
    ) -> None:
        radius = max(2, int(sim.config.catalyst_radius * camera.zoom))
        for center_world in sim.catalyst_centers:
            center = camera.world_to_screen(center_world, screen_size)
            if (
                -radius - 20 <= center.x <= screen_size[0] + radius + 20
                and -radius - 20 <= center.y <= screen_size[1] + radius + 20
            ):
                pygame.draw.circle(screen, (72, 76, 80), center, radius)
                pygame.draw.circle(screen, (122, 128, 132), center, radius, width=max(1, int(3 * camera.zoom)))

        site_screen = camera.world_to_screen_array(sim.site_positions, screen_size)
        site_r = max(2, int(sim.config.site_radius * camera.zoom))
        colors = {
            int(SITE_EMPTY): (224, 229, 232),
            int(SITE_A): (241, 163, 66),
            int(SITE_B): (70, 199, 188),
        }
        for pos, state in zip(site_screen, sim.site_states):
            x, y = int(pos[0]), int(pos[1])
            if -20 <= x <= screen_size[0] + 20 and -20 <= y <= screen_size[1] + 20:
                pygame.draw.circle(screen, colors[int(state)], (x, y), site_r)
                pygame.draw.circle(screen, (20, 24, 28), (x, y), site_r, 1)

    def _draw_particles(
        self,
        screen: pygame.Surface,
        sim: SurfaceReactionSimulation,
        camera: Camera,
        screen_size: tuple[int, int],
    ) -> None:
        if len(sim.positions) == 0:
            return

        screen_positions = camera.world_to_screen_array(sim.positions, screen_size)
        visible = (
            (screen_positions[:, 0] >= -8)
            & (screen_positions[:, 0] <= screen_size[0] + 8)
            & (screen_positions[:, 1] >= -8)
            & (screen_positions[:, 1] <= screen_size[1] + 8)
        )
        if not np.any(visible):
            return

        points = screen_positions[visible]
        species = sim.species[visible]
        radius = max(1, int(sim.config.particle_radius * camera.zoom))
        for sp, color in ((SPECIES_A, (244, 176, 79)), (SPECIES_B, (82, 212, 202))):
            sp_points = points[species == sp]
            for p in sp_points:
                pygame.draw.circle(screen, color, (int(p[0]), int(p[1])), radius)

    def _draw_site_legend(self, screen: pygame.Surface) -> None:
        # Keep this out of the control panel; it anchors the chemistry colors.
        x = self.app.control_panel.width + 18
        y = 16
        items = [("A", (244, 176, 79)), ("B", (82, 212, 202)), ("*", (224, 229, 232))]
        for i, (label, color) in enumerate(items):
            px = x + i * 54
            pygame.draw.circle(screen, color, (px, y + 9), 6)
            text = self.app.font_small.render(label, True, (210, 218, 224))
            screen.blit(text, (px + 11, y))


class CatalysisApp:
    """Owns pygame lifecycle, event handling, rendering, and simulation clock."""

    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Langmuir-Hinshelwood Surface Reaction Simulation")
        self.windowed_size = (1280, 820)
        self.fullscreen = False
        self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.SysFont("segoeui", 24, bold=True)
        self.font_ui = pygame.font.SysFont("segoeui", 15, bold=True)
        self.font_small = pygame.font.SysFont("segoeui", 14)

        self.sim = SurfaceReactionSimulation()
        self.camera = Camera()
        self.steps_per_second = 60
        self.pending_catalyst_count = self.sim.config.catalyst_count
        self.paused = False
        self.accumulator = 0.0
        self.running = True
        self.panning = False

        self.plotter = MatplotlibPlotter()
        self.control_panel = ControlPanel(self)
        self.renderer = SimulationRenderer(self)

    def run(self) -> None:
        while self.running:
            real_dt = self.clock.tick(60) / 1000.0
            self._handle_events()
            self._advance_simulation(real_dt)
            self._draw_frame()
        pygame.quit()

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                continue

            if event.type == pygame.VIDEORESIZE and not self.fullscreen:
                self.windowed_size = (max(900, event.w), max(640, event.h))
                self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
                continue

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE,):
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.toggle_pause()
                elif event.key == pygame.K_r:
                    self.reset_simulation()
                elif event.key in (pygame.K_f, pygame.K_F11):
                    self.toggle_fullscreen()

            if self.control_panel.handle_event(event):
                continue

            if event.type == pygame.MOUSEWHEEL:
                mouse_pos = pygame.mouse.get_pos()
                if not self._mouse_over_overlay(mouse_pos):
                    self.camera.zoom_at(mouse_pos, event.y, self.screen.get_size())

            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1 and not self._mouse_over_overlay(event.pos):
                    self.panning = True
                elif event.button in (2, 3):
                    self.panning = True

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button in (1, 2, 3):
                    self.panning = False

            elif event.type == pygame.MOUSEMOTION and self.panning:
                self.camera.pan_pixels(event.rel)

    def _mouse_over_overlay(self, pos: tuple[int, int]) -> bool:
        return self.control_panel.wants_mouse(pos) or self._plot_rect().collidepoint(pos)

    def _advance_simulation(self, real_dt: float) -> None:
        if self.paused:
            return

        step_dt = 1.0 / max(1, self.steps_per_second)
        self.accumulator += min(real_dt, 0.25)
        max_steps_per_frame = 12
        steps = 0
        while self.accumulator >= step_dt and steps < max_steps_per_frame:
            self.sim.step(step_dt)
            self.accumulator -= step_dt
            steps += 1

        # Avoid a spiral of death if the user asks for more simulation work than
        # the machine can draw. The slider still increases physical dt cadence,
        # but visual smoothness stays protected.
        if steps == max_steps_per_frame:
            self.accumulator = min(self.accumulator, step_dt)

    def _draw_frame(self) -> None:
        self.renderer.draw()
        self._draw_plot()
        self.control_panel.draw(self.screen)
        pygame.display.flip()

    def _plot_rect(self) -> pygame.Rect:
        w, h = self.screen.get_size()
        plot_w = min(520, max(360, w - self.control_panel.width - 60))
        plot_h = 310
        return pygame.Rect(w - plot_w - 18, h - plot_h - 18, plot_w, plot_h)

    def _draw_plot(self) -> None:
        rect = self._plot_rect()
        surface = self.plotter.render(self.sim.history)
        if surface.get_size() != rect.size:
            surface = pygame.transform.smoothscale(surface, rect.size)
        pygame.draw.rect(self.screen, (10, 12, 15), rect.inflate(8, 8), border_radius=8)
        pygame.draw.rect(self.screen, (83, 93, 103), rect.inflate(8, 8), 1, border_radius=8)
        self.screen.blit(surface, rect)

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def reset_simulation(self) -> None:
        self.sim.reset(self.sim.config.initial_a, self.pending_catalyst_count)
        self.accumulator = 0.0
        self.plotter.render(self.sim.history, force=True)

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.windowed_size = self.screen.get_size()
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)


def run_headless_smoke_test() -> None:
    """Fast non-GUI check used during development and CI."""

    sim = SurfaceReactionSimulation(seed=7)
    for _ in range(240):
        sim.step(1.0 / 120.0)
    free_a, free_b, ads_a, ads_b, vacant = sim.counts()
    total = free_a + free_b + ads_a + ads_b
    expected = sim.config.initial_a
    if total != expected:
        raise RuntimeError(f"mass balance failed: expected {expected}, got {total}")
    print(
        "smoke ok:",
        f"t={sim.time_s:.2f}s",
        f"free_A={free_a}",
        f"free_B={free_b}",
        f"A*={ads_a}",
        f"B*={ads_b}",
        f"vacant={vacant}",
    )


def main() -> None:
    if "--headless-smoke" in sys.argv:
        # Useful on machines without an attached display. No pygame window is
        # created in this path.
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        run_headless_smoke_test()
        return

    app = CatalysisApp()
    app.run()


if __name__ == "__main__":
    main()
