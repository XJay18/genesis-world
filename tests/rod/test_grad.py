import numpy as np
import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from ..grad.conftest import step_overwrites  # noqa: F401
from ..utils.assertions import assert_allclose, assert_equal

pytestmark = [pytest.mark.precision("64")]


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
@pytest.mark.parametrize(
    "case, pad_n_boxes",
    [
        ("constrained", 1),
        ("damped", 1),
        ("turned", 1),
        ("inextensible", 1),
        ("inextensible_stiff", 1),
        ("inextensible_near_cap", 1),
        ("contact", 1),
        ("contact_broadphase", 1),
        ("contact_stale", 1),
        ("contact_rest", 1),
        ("plane", 1),
        ("box", 1),
        ("free_box", 1),
        ("pressed_box", 1),
        ("post", 1),
        ("squeeze", 1),
        ("squeeze_boxes", 3),
    ],
)
def test_initial_state_and_stiffness_grad_matches_fd(case, backend, two_pad_gripper, show_viewer):
    n_verts, n_steps = 20, 50
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            substeps=5,
            requires_grad=True,
        ),
        rod_options=gs.options.RodOptions(
            damping=10.0,
            angular_damping=5.0,
            # A multiplier under the number of possible pairs of edges brings the broadphase in, and a margin under the
            # moves of the projections the search of the pairs outside of its candidates
            multiplier_contact_candidates=4 if case in ("contact_broadphase", "contact_stale") else 32,
            contact_margin=1e-6 if case == "contact_stale" else None,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.4, -0.6, 0.6),
            camera_lookat=(0.1, 0.0, 0.4),
        ),
        show_viewer=show_viewer,
    )
    # The stiff inextensible rod is past the cap of its stretching force (see 'K' of the rod material), at 1.6e7 here,
    # and the other one just below it
    stiffness = {"inextensible_stiff": 1e8, "inextensible_near_cap": 1.5e7}.get(case, 1e6)
    material = gs.materials.Rod.Base(
        K=stiffness,
        stretching_damping=1e4 if case == "damped" else 0.0,
        E=1e5,
        G=1e4,
        inextensible=case in ("inextensible", "inextensible_stiff", "inextensible_near_cap"),
        segment_mass=0.02,
        segment_radius=0.005,
    )
    length = (n_verts - 1) * 0.01
    if case in ("contact", "contact_broadphase", "contact_stale", "contact_rest"):
        # A free rod dropped across a fixed one, starting just above it, or lying on it at rest, where the friction of
        # their contact sticks without any slip
        scene.add_entity(
            morph=gs.morphs.ParameterizedRod(
                n_vertices=n_verts,
                interval=0.01,
                axis="y",
                pos=(0.0, -0.5 * length, 0.3),
                fixed=True,
            ),
            material=material,
        )
    if case in ("plane", "pressed_box"):
        # A free rod sliding on a plane it collides with, or the ground under the pressed box
        scene.add_entity(
            morph=gs.morphs.Plane(),
            material=gs.materials.Rigid(
                needs_coup=True,
                coup_friction=0.1,
            ),
        )
    if case == "post":
        # A free rod lying across a fixed post, which touches it inside the edge in its middle
        scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=0.0075,
                height=0.1,
                pos=(0.0, 0.0, 0.2),
                euler=(90.0, 0.0, 0.0),
                fixed=True,
            ),
            material=gs.materials.Rigid(
                needs_coup=True,
                coup_friction=0.3,
            ),
        )
    if case in ("squeeze", "squeeze_boxes"):
        # Two pads squeezing the middle of the rod with a constant force while they lift it, each taking the reaction of
        # the contacts that press the rod against the other, as one box or as three boxes overlapping into its shape
        gripper = scene.add_entity(
            morph=gs.morphs.MJCF(
                file=two_pad_gripper,
                pos=(0.0, 0.0, 0.3),
            ),
            material=gs.materials.Rigid(
                needs_coup=True,
                coup_friction=0.5,
                gravity_compensation=1.0,
            ),
        )
    if case in ("box", "free_box"):
        # A free rod sliding on a box, along the whole substep in the kinetic regime of its friction. The free box,
        # lighter than the rod and only carrying it, takes the reaction of the contacts, normal and tangential
        box = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, 0.2),
                size=(0.4, 0.1, 0.02),
                fixed=case == "box",
            ),
            material=gs.materials.Rigid(
                rho=0.3 / (0.4 * 0.1 * 0.02),
                needs_coup=True,
                coup_friction=0.3,
                gravity_compensation=1.0,
            ),
        )
    if case == "pressed_box":
        # A free rod sliding on a free box of 30 g that its weight presses onto the ground, which holds the box in place
        box = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, 0.01),
                size=(0.4, 0.1, 0.02),
            ),
            material=gs.materials.Rigid(
                rho=0.03 / (0.4 * 0.1 * 0.02),
                needs_coup=True,
                coup_friction=0.3,
            ),
        )
    rod_pos = {
        "contact": (-0.5 * length, 0.0, 0.3105),
        "contact_broadphase": (-0.5 * length, 0.0, 0.3105),
        "contact_stale": (-0.5 * length, 0.0, 0.3105),
        "contact_rest": (-0.5 * length, 0.0, 0.31),
        "plane": (-0.5 * length, 0.0, 0.005),
        "box": (-0.5 * length, 0.0, 0.215),
        "free_box": (-0.5 * length, 0.0, 0.215),
        "pressed_box": (-0.5 * length, 0.0, 0.025),
        "post": (-0.5 * length, 0.0, 0.2 + 0.0075 + 0.005 + 1e-4),
        "squeeze": (-0.5 * length, 0.0, 0.3),
        "squeeze_boxes": (-0.5 * length, 0.0, 0.3),
    }.get(case, (0.0, 0.0, 0.5))
    rod = scene.add_entity(
        morph=gs.morphs.ParameterizedRod(
            n_vertices=n_verts,
            interval=0.01,
            pos=rod_pos,
        ),
        material=material,
    )
    scene.build()

    rng = np.random.default_rng(0)
    weights = torch.tensor(rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device)
    inputs = dict(
        pos=rod.init_positions,
        vel=torch.tensor(0.1 * rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device),
        theta=torch.tensor(0.3 * rng.standard_normal(n_verts - 1), dtype=gs.tc_float, device=gs.device),
        E=torch.tensor(1e5, dtype=gs.tc_float, device=gs.device),
        K=torch.tensor(stiffness, dtype=gs.tc_float, device=gs.device),
        G=torch.tensor(1e4, dtype=gs.tc_float, device=gs.device),
    )
    if case == "damped":
        inputs["D"] = torch.tensor(1e4, dtype=gs.tc_float, device=gs.device)
    if case == "turned":
        # Frames turned by whole turns about their edges, which put the differences of the angles of neighbouring edges
        # past half a turn while leaving the frames as they are
        inputs["theta"] += 2.0 * np.pi * (torch.arange(n_verts - 1, device=gs.device) % 3)
    if case in ("contact", "contact_broadphase", "contact_stale"):
        inputs["vel"][:, 2] -= 0.5
    if case == "contact_rest":
        inputs["vel"] = torch.zeros_like(inputs["vel"])
    if case in ("box", "free_box", "pressed_box"):
        inputs["vel"][:, 0] += 0.3
    if case in ("free_box", "pressed_box"):
        box_weights = torch.tensor(rng.standard_normal(3), dtype=gs.tc_float, device=gs.device)
    if case in ("squeeze", "squeeze_boxes"):
        lift_dof = gripper.get_joint("lift").dofs_idx_local
        pads_dof = [gripper.get_joint(name).dofs_idx_local[0] for name in ("left_close", "right_close")]

    def rollout(pos, vel, theta, E, K, G, D=None):
        scene.reset()
        # One end of the rod is held, by constraints to world targets or by fixed vertices, which the reset releases
        if case in ("constrained", "damped"):
            rod.set_vertex_constraints([0, 1], target_poss=rod.init_positions[:2])
        if case in ("inextensible", "inextensible_stiff", "inextensible_near_cap"):
            rod.set_verts_fixed(True, [0, 1])
        if case in ("squeeze", "squeeze_boxes"):
            # The pads start 0.1 mm off the rod
            gripper.set_dofs_position(0.0099, pads_dof)
            gripper.control_dofs_force(5.0, pads_dof)
        rod.set_position(pos)
        rod.set_velocity(vel)
        rod.set_edges_theta(theta)
        rod.set_bending_stiffness(E)
        rod.set_stretching_stiffness(K)
        rod.set_twisting_stiffness(G)
        if D is not None:
            rod.set_stretching_damping(D)
        for _ in range(n_steps):
            if case in ("squeeze", "squeeze_boxes"):
                gripper.set_dofs_velocity(0.2, lift_dof)
            scene.step()
        loss = (rod.get_verts_pos() * weights).sum() + (rod.get_edges_theta() ** 2).sum()
        if case in ("free_box", "pressed_box"):
            loss = loss + (box.get_pos() * box_weights).sum()
        return loss

    inputs_ad = {name: value.clone().requires_grad_() for name, value in inputs.items()}
    rollout(**inputs_ad).backward()

    # Directional derivatives along a random direction, each with the step and the tolerance (relative to the finite
    # difference) its measured floor sets. The stretching stiffness makes the rollout so sensitive to the positions that
    # they take the smallest step. An inextensible rod hardly feels its stretching stiffness, whose derivative takes a
    # larger step, and so does the stretching damping, whose strain rate the projections of a stiff rod mostly damp
    # already. The contacts with the plane, the box, the post and the pads make the rollout piecewise smooth in the
    # positions and stiffnesses, whose finite differences do not converge there, and take smaller steps for the
    # velocities and the bending stiffness. The post touches the rod inside an edge, which both of its vertices share.
    # The pads switch a contact within a few steps of the velocity of the squeezed rod, whose loss is rough below that
    # scale, which bounds the tolerance of its velocity. The contacts between the edges of the rod switch within the
    # steps of the positions and the stretching stiffness that the other cases take, so they take ten times smaller
    # ones. The contacts of the rod see the pressed box through its response to the contacts holding it on the ground,
    # which carries no gradient (see 'func_rod_rigid_links_response' in legacy_coupler.py): the velocity takes a bias
    # that no step removes, which its tolerance bounds. The inextensible rods past and just below the cap of their
    # stretching stiffness are pinned to their own floors: below the cap, the derivative of the stiffness is a hundred
    # times smaller than at 1e6, the drift its force pulls back shrinking as it stiffens, and sits at a higher floor.
    is_rod_contact = case in ("contact", "contact_broadphase", "contact_stale", "contact_rest")
    is_stiff_inextensible = case in ("inextensible_stiff", "inextensible_near_cap")
    steps_and_tols = {
        "pos": (1e-8 if is_rod_contact else 1e-7, 2e-6 if is_stiff_inextensible else 5e-5),
        "vel": (
            {
                "free_box": 3e-7,
                "pressed_box": 3e-7,
                "box": 1e-6,
                "plane": 1e-6,
                "post": 6e-7,
                "squeeze": 1.5e-6,
                "squeeze_boxes": 5e-6,
            }.get(case, 1e-5),
            {
                "free_box": 5e-6,
                "pressed_box": 5e-4,
                "post": 5e-7,
                "squeeze": 2e-6,
                "squeeze_boxes": 2e-7,
                "inextensible_stiff": 5e-7,
                "inextensible_near_cap": 5e-7,
            }.get(case, 2e-6),
        ),
        "theta": (3e-5, 2e-8),
        "E": (
            {"free_box": 3e-6, "pressed_box": 3e-6, "box": 1e-5, "plane": 1e-5, "post": 2e-5}.get(case, 1e-4),
            {
                "pressed_box": 1e-5,
                "squeeze": 5e-7,
                "squeeze_boxes": 5e-7,
                "inextensible_stiff": 2e-6,
                "inextensible_near_cap": 2e-6,
            }.get(case, 5e-6),
        ),
        "K": (
            1e-3 if case in ("inextensible", "inextensible_near_cap") else 1e-5 if is_rod_contact else 1e-4,
            1e-4 if case == "inextensible_near_cap" else 5e-5,
        ),
        "G": (3e-4, 2e-6 if is_stiff_inextensible else 5e-6),
        "D": (1e-3, 5e-6),
    }
    for name, value in inputs.items():
        if case in ("plane", "box", "free_box", "pressed_box", "post", "squeeze", "squeeze_boxes") and name not in (
            "vel",
            "E",
        ):
            continue
        direction = torch.tensor(rng.standard_normal(value.shape), dtype=gs.tc_float, device=gs.device)
        step, tol = steps_and_tols[name]
        eps = step * value if name in ("E", "K", "G", "D") else step
        with torch.no_grad():
            loss_plus = rollout(**{**inputs, name: value + eps * direction})
            loss_minus = rollout(**{**inputs, name: value - eps * direction})
        grad_fd = (loss_plus - loss_minus) / (2.0 * eps)
        grad_ad = (inputs_ad[name].grad * direction).sum()
        if case == "inextensible_stiff" and name == "K":
            # A stiffness past the cap leaves the rollout unchanged, and its derivative is zero
            assert_equal(torch.stack([grad_ad, grad_fd]), 0.0)
        else:
            assert abs(grad_ad - grad_fd) <= tol * abs(grad_fd), name


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_rod_substep_velocity_grad_matches_fd(backend, show_viewer):
    n_verts, n_steps = 10, 2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            substeps=5,
            requires_grad=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -0.4, 0.4),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    # A rod sliding on a fixed box, starting 1 mm inside it, which the moves of the rod alone out of the box take back
    # over the substeps without changing its velocity
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.2),
            size=(0.4, 0.1, 0.02),
            fixed=True,
        ),
        material=gs.materials.Rigid(
            needs_coup=True,
            coup_friction=0.3,
        ),
    )
    rod = scene.add_entity(
        morph=gs.morphs.ParameterizedRod(
            n_vertices=n_verts,
            interval=0.01,
            pos=(-0.045, 0.0, 0.214),
        ),
        material=gs.materials.Rod.Base(
            segment_mass=0.02,
            segment_radius=0.005,
        ),
    )
    scene.build()

    rng = np.random.default_rng(0)
    weights = torch.tensor(rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device)
    inputs = dict(
        pos=rod.init_positions,
        vel=torch.tensor(
            [0.3, 0.0, 0.0] + 0.1 * rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device
        ),
    )

    def rollout(pos, vel):
        scene.reset()
        rod.set_position(pos)
        rod.set_velocity(vel)
        for _ in range(n_steps):
            scene.step()
        return (rod.get_verts_substep_vel() * weights).sum()

    inputs_ad = {name: value.clone().requires_grad_() for name, value in inputs.items()}
    rollout(**inputs_ad).backward()

    # Directional derivatives along a random direction, with the step and the tolerance their measured floors set
    steps_and_tols = {
        "pos": (1e-8, 1e-7),
        "vel": (3e-5, 5e-8),
    }
    for name, value in inputs.items():
        direction = torch.tensor(rng.standard_normal(value.shape), dtype=gs.tc_float, device=gs.device)
        step, tol = steps_and_tols[name]
        with torch.no_grad():
            loss_plus = rollout(**{**inputs, name: value + step * direction})
            loss_minus = rollout(**{**inputs, name: value - step * direction})
        grad_fd = (loss_plus - loss_minus) / (2.0 * step)
        grad_ad = (inputs_ad[name].grad * direction).sum()
        assert abs(grad_ad - grad_fd) <= tol * abs(grad_fd), name


@pytest.mark.required
@pytest.mark.parametrize("is_loop", [False, True])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_projected_bending_grad_matches_fd(is_loop, backend, show_viewer):
    n_verts, n_steps = 10, 10
    # The substep is twice the stability limit sqrt(m l^3 / (pi r^4 E)) = 2.3 ms of the explicit bending of this rod,
    # whose bending the projections resolve
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=5e-3,
            substeps=1,
            requires_grad=True,
        ),
        rod_options=gs.options.RodOptions(
            damping=10.0,
            angular_damping=5.0,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, -0.3, 0.6),
            camera_lookat=(0.05, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    # A cantilever straight at rest, or a loop curved at rest, whose last hinge takes a fourth color in the projection
    # of the bending
    if is_loop:
        morph = gs.morphs.ParameterizedRod(
            type="circle",
            n_vertices=n_verts,
            radius=0.005 / np.sin(np.pi / n_verts),
            pos=(0.0, 0.0, 0.5),
        )
    else:
        morph = gs.morphs.ParameterizedRod(
            n_vertices=n_verts,
            interval=0.01,
            pos=(0.0, 0.0, 0.5),
        )
    rod = scene.add_entity(
        morph=morph,
        material=gs.materials.Rod.Base(
            E=1e5,
            G=1e4,
            segment_mass=1e-3,
            segment_radius=0.005,
        ),
    )
    scene.build()

    # The cantilever is held at its first edge, released from an arc bending it up by a quarter turn, the loop released
    # from its rest shape dented at random
    rng = np.random.default_rng(0)
    if is_loop:
        pos = tensor_to_array(rod.get_verts_pos()) + 2e-3 * rng.standard_normal((n_verts, 3))
    else:
        radius = (n_verts - 1) * 0.01 / (0.5 * np.pi)
        angles = 0.01 / radius * np.arange(n_verts)
        pos = np.stack([radius * np.sin(angles), np.zeros(n_verts), 0.5 + radius * (1.0 - np.cos(angles))], -1)
    n_edges = rod.n_edges
    weights = torch.tensor(rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device)
    inputs = dict(
        pos=torch.tensor(pos, dtype=gs.tc_float, device=gs.device),
        vel=torch.tensor(0.1 * rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device),
        theta=torch.tensor(0.3 * rng.standard_normal(n_edges), dtype=gs.tc_float, device=gs.device),
        E=torch.tensor(1e5, dtype=gs.tc_float, device=gs.device),
        G=torch.tensor(1e4, dtype=gs.tc_float, device=gs.device),
    )

    def rollout(pos, vel, theta, E, G):
        scene.reset()
        if not is_loop:
            rod.set_verts_fixed(True, [0, 1])
        rod.set_position(pos)
        rod.set_velocity(vel)
        rod.set_edges_theta(theta)
        rod.set_bending_stiffness(E)
        rod.set_twisting_stiffness(G)
        for _ in range(n_steps):
            scene.step()
        return (rod.get_verts_pos() * weights).sum() + (rod.get_edges_theta() ** 2).sum()

    inputs_ad = {name: value.clone().requires_grad_() for name, value in inputs.items()}
    rollout(**inputs_ad).backward()

    # Directional derivatives along a random direction, with the step and the tolerance their measured floors
    # |ad - fd| / (1 + |fd|) set. The twist angles of the edges follow the bending in the projections at an inertia
    # raised in proportion to the twisting stiffness, whose inverse curves the rollout of the cantilever along it, and
    # calls for a shorter step. The derivatives check how the twist angles enter the projections, and the angular
    # momentum a spinning rod curved at rest keeps checks the way they turn
    if is_loop:
        steps_and_tols = {
            "pos": (9e-8, 1e-8),
            "vel": (3e-5, 1e-9),
            "theta": (9e-5, 2e-9),
            "E": (9e-5, 5e-10),
            "G": (3e-3, 1e-10),
        }
    else:
        steps_and_tols = {
            "pos": (3e-8, 2e-9),
            "vel": (3e-5, 1e-10),
            "theta": (3e-4, 1e-10),
            "E": (3e-5, 1e-10),
            "G": (9e-6, 1e-10),
        }
    for name, value in inputs.items():
        # The stiffnesses move in proportion to their value, the derivatives being taken per relative change
        direction = torch.tensor(rng.standard_normal(value.shape), dtype=gs.tc_float, device=gs.device)
        if name in ("E", "G"):
            direction = direction * value
        step, tol = steps_and_tols[name]
        with torch.no_grad():
            loss_plus = rollout(**{**inputs, name: value + step * direction})
            loss_minus = rollout(**{**inputs, name: value - step * direction})
        grad_fd = (loss_plus - loss_minus) / (2.0 * step)
        grad_ad = (inputs_ad[name].grad * direction).sum()
        assert abs(grad_ad - grad_fd) <= tol * (1.0 + abs(grad_fd)), name


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_rod_contact_outside_candidates_grad_matches_fd(backend, show_viewer):
    n_verts_b, n_verts_a, dent, n_steps = 21, 11, 0.005, 3
    # Three vertices of the rod B are thrown down so that integrating them dents it, and the inextensibility pulls them
    # back up into the rod A, which sits beyond the contact distance when the broadphase runs. With a margin this small,
    # the pair is outside of the candidates and only the fallback finds it. The rod B crosses the rod A inside one of its
    # edges, where the contacts are differentiable. RodOptions are shared by the rods of a solver, so the reference
    # testing all the pairs of edges takes a second scene.
    pos_by_config = []
    for multiplier_contact_candidates, contact_margin in ((100000, None), (4, 1e-6)):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=1e-3,
                substeps=1,
                gravity=(0.0, 0.0, 0.0),
                requires_grad=True,
            ),
            rod_options=gs.options.RodOptions(
                contact_margin=contact_margin,
                multiplier_contact_candidates=multiplier_contact_candidates,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.2, -0.3, 0.2),
                camera_lookat=(0.0, 0.0, 0.0),
            ),
            show_viewer=show_viewer,
        )
        rod_b, rod_a = (
            scene.add_entity(
                morph=gs.morphs.ParameterizedRod(
                    n_vertices=n_verts,
                    interval=0.01,
                    axis=axis,
                    pos=pos,
                ),
                material=gs.materials.Rod.Base(
                    E=1e5,
                    G=1e4,
                    inextensible=True,
                    segment_mass=0.002,
                    segment_radius=radius,
                ),
            )
            for n_verts, axis, pos, radius in (
                (n_verts_b, "x", (-0.1, 0.0, 0.0), 0.005),
                (n_verts_a, "y", (0.0, -0.0475, -dent + 0.007 + 3e-5), 0.002),
            )
        )
        # Far from them, a comb of short rods whose bounding spheres overlap while their capsules stay apart by more
        # than the margin, more pairs of edges than the free slots of the candidates hold. Only pairs in contact take a
        # slot, so that none of them does once the environment goes past the margin
        teeth = [
            scene.add_entity(
                morph=gs.morphs.ParameterizedRod(
                    n_vertices=3,
                    interval=0.01,
                    axis="y",
                    pos=(0.5 + 0.0011 * i_tooth, 0.0, 0.0),
                ),
                material=gs.materials.Rod.Base(
                    segment_radius=0.0005,
                ),
            )
            for i_tooth in range(16)
        ]
        # Past the comb, two short free rods cross two fixed rods exactly at a vertex: the first lies across the vertex
        # shared by two fixed edges, the second has its middle vertex over the inside of a fixed edge. The positions are
        # binary fractions, which keep the crossings exact through rounding
        for x_fixed in (0.625 - 2**-8, 0.75 - 2**-9):
            scene.add_entity(
                morph=gs.morphs.ParameterizedRod(
                    n_vertices=3,
                    interval=2**-8,
                    axis="x",
                    pos=(x_fixed, 0.0, 0.0),
                    fixed=True,
                ),
                material=gs.materials.Rod.Base(
                    segment_radius=0.005,
                ),
            )
        rods_crossing = tuple(
            scene.add_entity(
                morph=gs.morphs.ParameterizedRod(
                    n_vertices=3,
                    interval=2**-9,
                    axis="y",
                    pos=pos,
                ),
                material=gs.materials.Rod.Base(
                    E=1e5,
                    G=1e4,
                    inextensible=True,
                    segment_mass=0.002,
                    segment_radius=0.001,
                ),
            )
            for pos in ((0.625, -(2**-10), 0.005), (0.75, -(2**-9), 0.005))
        )
        # Further, a fixed rod overlapping a short free rod by 3 mm pushes it at the first projection into another
        # short rod, which lies beyond the reach of their bounding spheres until then: that pair comes into contact,
        # outside of the candidates, from a later projection on. The rods cross inside their edges, where the contacts
        # are differentiable
        scene.add_entity(
            morph=gs.morphs.ParameterizedRod(
                n_vertices=3,
                interval=0.004,
                axis="x",
                pos=(0.296, 0.001, 0.0),
                fixed=True,
            ),
            material=gs.materials.Rod.Base(
                segment_radius=0.005,
            ),
        )
        rod_pushed, rod_hit = (
            scene.add_entity(
                morph=gs.morphs.ParameterizedRod(
                    n_vertices=3,
                    interval=0.002,
                    axis=axis,
                    pos=pos,
                ),
                material=gs.materials.Rod.Base(
                    E=1e5,
                    G=1e4,
                    inextensible=True,
                    segment_mass=0.002,
                    segment_radius=0.001,
                ),
            )
            for axis, pos in (("y", (0.302, -0.002, 0.003)), ("x", (0.299, 0.001, 0.0075)))
        )
        scene.build()

        vel = torch.zeros((n_verts_b, 3), dtype=gs.tc_float, device=gs.device)
        vel[n_verts_b // 2 - 1 : n_verts_b // 2 + 2, 2] = -dent / 1e-3

        def rollout(vel, vel_pushed, vel_crossing):
            scene.reset()
            rod_b.set_velocity(vel)
            rod_pushed.set_velocity(vel_pushed)
            for rod, vel_rod in zip(rods_crossing, vel_crossing):
                rod.set_velocity(vel_rod)
            for _ in range(n_steps):
                scene.step()
            loss = (rod_b.get_verts_pos() * weights).sum() + (rod_hit.get_verts_pos() * weights_hit).sum()
            pos_crossing = torch.stack([rod.get_verts_pos() - rod.init_positions for rod in rods_crossing])
            return loss, (pos_crossing * weights_crossing).sum()

        with torch.no_grad():
            scene.reset()
            rod_b.set_velocity(vel)
            scene.step()
        pos_by_config.append(
            torch.cat(
                [
                    rod_b.get_verts_pos(),
                    rod_a.get_verts_pos(),
                    *[tooth.get_verts_pos() for tooth in teeth],
                    rod_pushed.get_verts_pos(),
                    rod_hit.get_verts_pos(),
                ]
            )
        )
    assert_allclose(pos_by_config[1], pos_by_config[0], atol=1e-12)

    # The contacts are real and come from the fallback: the broadphase listed no pair of edges of the rods B and A nor
    # of the pushed and the hit rods, the environment went past the margin, and the contacts moved the rod A and the
    # hit rod up
    solver = scene.rod_solver
    assert solver.has_broadphase
    assert qd_to_numpy(solver.rod_state.broadphase.is_stale)[0]
    n_edges_b = n_verts_b - 1
    n_edges_hit = rod_hit.n_edges
    edges_idx = qd_to_numpy(solver.rod_state.edge_pairs.edges_idx)[:, 0]
    n_candidates = int(qd_to_numpy(solver.rod_state.broadphase.n_candidates)[0])
    assert not ((edges_idx[:n_candidates, 0] < n_edges_b) & (edges_idx[:n_candidates, 1] >= n_edges_b)).any()
    assert not (edges_idx[:n_candidates, 1] >= solver.n_edges - n_edges_hit).any()
    assert (pos_by_config[1][n_verts_b : n_verts_b + n_verts_a, 2] - rod_a.init_positions[:, 2]).abs().max() > 1e-5
    assert (pos_by_config[1][-rod_hit.n_verts :, 2] - rod_hit.init_positions[:, 2]).max() > 1e-4
    # The pushed and the hit rods claimed their slots after the first projection
    n_edges = solver.n_edges
    iters_claimed = qd_to_numpy(solver.rod_state.edge_pairs.iter_claimed)[:, 0]
    is_late_pair = (edges_idx[:, 0] >= n_edges - 2 * n_edges_hit) & (edges_idx[:, 1] >= n_edges - n_edges_hit)
    assert is_late_pair.any() and (iters_claimed[is_late_pair] >= 1).all()

    # The derivatives along the velocities of the rod B and of the pushed rod, the latter through the contacts of the
    # pair claimed late, with the hit rod in the loss
    rng = np.random.default_rng(0)
    weights = torch.tensor(rng.standard_normal((n_verts_b, 3)), dtype=gs.tc_float, device=gs.device)
    direction = torch.tensor(rng.standard_normal((n_verts_b, 3)), dtype=gs.tc_float, device=gs.device)
    weights_hit = torch.tensor(rng.standard_normal((rod_hit.n_verts, 3)), dtype=gs.tc_float, device=gs.device)
    direction_pushed = torch.tensor(rng.standard_normal((rod_pushed.n_verts, 3)), dtype=gs.tc_float, device=gs.device)
    weights_crossing = torch.tensor(rng.standard_normal((2, 3, 3)), dtype=gs.tc_float, device=gs.device)
    vel_pushed = torch.zeros((rod_pushed.n_verts, 3), dtype=gs.tc_float, device=gs.device)
    vel_crossing = torch.zeros((2, 3, 3), dtype=gs.tc_float, device=gs.device)
    vel_ad, vel_pushed_ad, vel_crossing_ad = (v.clone().requires_grad_() for v in (vel, vel_pushed, vel_crossing))
    sum(rollout(vel_ad, vel_pushed_ad, vel_crossing_ad)).backward()
    step = 1e-5
    for grad, inputs_plus, inputs_minus, tol in (
        (
            (vel_ad.grad * direction).sum(),
            (vel + step * direction, vel_pushed, vel_crossing),
            (vel - step * direction, vel_pushed, vel_crossing),
            2e-9,
        ),
        (
            (vel_pushed_ad.grad * direction_pushed).sum(),
            (vel, vel_pushed + step * direction_pushed, vel_crossing),
            (vel, vel_pushed - step * direction_pushed, vel_crossing),
            1e-8,
        ),
    ):
        with torch.no_grad():
            grad_fd = (rollout(*inputs_plus)[0] - rollout(*inputs_minus)[0]) / (2.0 * step)
        assert abs(grad - grad_fd) <= tol * abs(grad_fd)

    # The rods crossing at a vertex hold their crossings exactly, by symmetry. A move of the free rods to +x past the
    # shared vertex and to -y past their middle vertex brings the crossings inside the edges that start there, the side
    # whose derivative the closest points take at an exact crossing (see func_closest_points_of_edges)
    direction_crossing = torch.zeros((2, 3, 3), dtype=gs.tc_float, device=gs.device)
    direction_crossing[0, :, 0] = 1.0
    direction_crossing[1, :, 1] = -1.0
    step_crossing = 1e-6
    with torch.no_grad():
        loss_crossing = rollout(vel, vel_pushed, vel_crossing)[1]
        loss_crossing_plus = rollout(vel, vel_pushed, vel_crossing + step_crossing * direction_crossing)[1]
    grad_fd = (loss_crossing_plus - loss_crossing) / step_crossing
    assert abs((vel_crossing_ad.grad * direction_crossing).sum() - grad_fd) <= 2e-5 * abs(grad_fd)


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_mpm_coupling_grad_matches_fd(backend, show_viewer):
    n_verts, n_steps = 6, 10
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            substeps=5,
            requires_grad=True,
        ),
        rod_options=gs.options.RodOptions(
            damping=10.0,
            angular_damping=5.0,
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.1, -0.1, -0.05),
            upper_bound=(0.1, 0.1, 0.15),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, -0.3, 0.2),
            camera_lookat=(0.0, 0.0, 0.07),
        ),
        show_viewer=show_viewer,
    )
    block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.05),
            size=(0.04, 0.04, 0.04),
        ),
        material=gs.materials.MPM.Elastic(
            E=1e4,
            rho=500.0,
        ),
    )
    # A rod thrown at the block at an angle, so that its contacts carry friction as well as the restitution
    rod = scene.add_entity(
        morph=gs.morphs.ParameterizedRod(
            n_vertices=n_verts,
            interval=0.01,
            pos=(-0.025, 0.003, 0.077),
        ),
        material=gs.materials.Rod.Base(
            E=1e5,
            G=1e4,
            restitution=0.3,
            segment_mass=0.002,
            segment_radius=0.005,
        ),
    )
    scene.build()

    rng = np.random.default_rng(0)
    rod_weights = torch.tensor(rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device)
    block_weights = torch.tensor(rng.standard_normal((block.n_particles, 3)), dtype=gs.tc_float, device=gs.device)
    inputs = dict(
        rod_vel=torch.tensor(
            [0.5, 0.25, -1.0] + 0.1 * rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device
        ),
        block_vel=torch.tensor([0.0, 0.0, 0.5], dtype=gs.tc_float, device=gs.device),
    )

    def rollout(rod_vel, block_vel):
        scene.reset()
        rod.set_velocity(rod_vel)
        block.set_velocity(block_vel)
        for _ in range(n_steps):
            scene.step()
        return (rod.get_verts_pos() * rod_weights).sum() + (block.get_particles_pos() * block_weights).sum()

    inputs_ad = {name: value.clone().requires_grad_() for name, value in inputs.items()}
    rollout(**inputs_ad).backward()

    # Directional derivatives along a random direction, with the step and the tolerance their measured floors set
    steps_and_tols = {"rod_vel": (1e-5, 1e-6), "block_vel": (1e-4, 1e-8)}
    for name, value in inputs.items():
        direction = torch.tensor(rng.standard_normal(value.shape), dtype=gs.tc_float, device=gs.device)
        step, tol = steps_and_tols[name]
        with torch.no_grad():
            loss_plus = rollout(**{**inputs, name: value + step * direction})
            loss_minus = rollout(**{**inputs, name: value - step * direction})
        grad_fd = (loss_plus - loss_minus) / (2.0 * step)
        grad_ad = (inputs_ad[name].grad * direction).sum()
        assert abs(grad_ad - grad_fd) <= tol * abs(grad_fd), name


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_mid_rollout_attachment_grad_matches_fd(backend, show_viewer):
    n_verts, n_steps, i_step_attach = 8, 10, 4
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            substeps=2,
            requires_grad=True,
        ),
        rod_options=gs.options.RodOptions(
            damping=10.0,
            angular_damping=5.0,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.25, -0.8, 0.7),
            camera_lookat=(0.25, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    # A box whose velocity the rollout drives, which no rod collides with
    link_box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.5),
            size=(0.04, 0.04, 0.04),
        ),
        material=gs.materials.Rigid(
            needs_coup=False,
            gravity_compensation=1.0,
        ),
    )
    # A free box rising into a rod, which pushes it back
    free_box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.5, 0.0, 0.48),
            size=(0.1, 0.1, 0.04),
        ),
        material=gs.materials.Rigid(
            rho=200.0,
            coup_friction=0.2,
        ),
    )
    rods = [
        scene.add_entity(
            morph=gs.morphs.ParameterizedRod(
                n_vertices=n_verts,
                interval=0.01,
                pos=pos,
            ),
            material=gs.materials.Rod.Base(
                K=1e4,
                E=1e4,
                G=1e3,
                inextensible=False,
                segment_mass=0.002,
                segment_radius=0.005,
            ),
        )
        for pos in ((0.02, 0.0, 0.5), (0.465, 0.0, 0.5057))
    ]
    scene.build()

    rng = np.random.default_rng(1)
    rods_weights = torch.tensor(rng.standard_normal((2, n_verts, 3)), dtype=gs.tc_float, device=gs.device)
    box_weights = torch.tensor(rng.standard_normal(3), dtype=gs.tc_float, device=gs.device)
    inputs = dict(
        rod_vel=torch.tensor(
            [0.0, 0.0, 0.3] + 0.1 * rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device
        ),
        link_vel=torch.tensor(0.2 * rng.standard_normal((n_steps, 3)), dtype=gs.tc_float, device=gs.device),
        # The loss has no kink within 5e-4 of this velocity along the direction of the check, so that every FD step
        # sees it smooth
        box_vel=torch.tensor([0.05, -0.02, 0.31], dtype=gs.tc_float, device=gs.device),
        E=torch.tensor(1e4, dtype=gs.tc_float, device=gs.device),
    )

    # The attached vertices with their links, their positions in the frame of the link as they are attached, and their
    # positions at the end of the rollout with the poses of the links then
    attached = ((rods[0], [0, 1], link_box), (rods[1], [0], free_box))
    attached_local_pos, attached_end_poses = [], []

    def rollout(rod_vel, link_vel, box_vel, E):
        scene.reset()
        rods[0].set_velocity(rod_vel)
        rods[1].set_velocity((0.0, 0.0, -0.4))
        rods[0].set_bending_stiffness(E)
        free_box.set_dofs_velocity(box_vel, dofs_idx_local=slice(0, 3))
        for i_step in range(n_steps):
            link_box.set_dofs_velocity(link_vel[i_step], dofs_idx_local=slice(0, 3))
            # The rods are grasped midway, by the driven box and by the free box
            if i_step == i_step_attach:
                rods[0].set_vertex_constraints([0, 1], link=link_box.base_link)
                rods[1].set_vertex_constraints(0, link=free_box.base_link)
                with torch.no_grad():
                    attached_local_pos[:] = [
                        gu.inv_transform_by_trans_quat(
                            tensor_to_array(rod.get_verts_pos()[verts_idx]),
                            tensor_to_array(link.get_pos()),
                            tensor_to_array(link.get_quat()),
                        )
                        for rod, verts_idx, link in attached
                    ]
            scene.step()
        with torch.no_grad():
            attached_end_poses[:] = [
                (
                    tensor_to_array(rod.get_verts_pos()[verts_idx]),
                    tensor_to_array(link.get_pos()),
                    tensor_to_array(link.get_quat()),
                )
                for rod, verts_idx, link in attached
            ]
        loss = (torch.stack([rod.get_verts_pos() for rod in rods]) * rods_weights).sum()
        # The velocities of the attached vertices, which their links give them
        for (rod, verts_idx, _), rod_weights in zip(attached, rods_weights):
            loss = loss + (rod.get_verts_vel()[verts_idx] * rod_weights[verts_idx]).sum()
        return loss + (free_box.get_pos() * box_weights).sum() + rods[0].get_geodesic_distance(2, 7)

    inputs_ad = {name: value.clone().requires_grad_() for name, value in inputs.items()}
    rollout(**inputs_ad).backward()
    # The attached vertices follow their links, placed at their targets at every substep
    for local_pos, (verts_pos, link_pos, link_quat) in zip(attached_local_pos, attached_end_poses):
        verts_target = gu.transform_by_trans_quat(local_pos, link_pos, link_quat)
        assert_allclose(verts_pos, verts_target, atol=1e-15)

    # Directional derivatives along a random direction, with the step and the tolerance their measured floors set
    steps_and_tols = {
        "rod_vel": (1e-5, 5e-8),
        "link_vel": (3e-4, 5e-11),
        "box_vel": (3e-5, 1e-8),
        "E": (1e-2, 5e-9),
    }
    for name, value in inputs.items():
        direction = torch.tensor(rng.standard_normal(value.shape), dtype=gs.tc_float, device=gs.device)
        step, tol = steps_and_tols[name]

        def central_difference(step):
            eps = step * value if name == "E" else step
            with torch.no_grad():
                loss_plus = rollout(**{**inputs, name: value + eps * direction})
                loss_minus = rollout(**{**inputs, name: value - eps * direction})
            return (loss_plus - loss_minus) / (2.0 * eps)

        grad_fd = central_difference(step)
        # The truncation error of the stiffness falls below the noise of the loss only at steps where that noise exceeds
        # the tolerance: the Richardson extrapolation of the steps h and 3h cancels its leading term instead
        if name == "E":
            grad_fd = (9.0 * grad_fd - central_difference(3.0 * step)) / 8.0
        grad_ad = (inputs_ad[name].grad * direction).sum()
        assert abs(grad_ad - grad_fd) <= tol * abs(grad_fd), name
        # The velocity of the driven box reaches the loss through the attachment alone
        if name == "link_vel":
            assert abs(grad_fd) > 1e-1


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_parallel_envs_grad_matches_single_env(backend, show_viewer):
    n_steps = 10

    def build_scene(n_envs):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=1e-3,
                substeps=5,
                requires_grad=True,
            ),
            rod_options=gs.options.RodOptions(
                damping=10.0,
                angular_damping=5.0,
                # A multiplier under the number of possible pairs of edges brings the broadphase in
                multiplier_contact_candidates=4,
            ),
            mpm_options=gs.options.MPMOptions(
                lower_bound=(-0.1, -0.1, -0.05),
                upper_bound=(0.1, 0.1, 0.15),
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.0, -1.5, 0.6),
                camera_lookat=(0.0, 0.0, 0.2),
            ),
            show_viewer=show_viewer,
        )
        material = gs.materials.Rod.Base(
            K=1e6,
            E=1e5,
            G=1e4,
            segment_mass=0.02,
            segment_radius=0.005,
            restitution=0.3,
        )
        # A rod sliding with friction on a free box, which takes the reaction of the contacts
        box = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.5, 0.0, 0.2),
                size=(0.4, 0.1, 0.02),
            ),
            material=gs.materials.Rigid(
                rho=0.3 / (0.4 * 0.1 * 0.02),
                needs_coup=True,
                coup_friction=0.3,
                gravity_compensation=1.0,
            ),
        )
        rod_on_box = scene.add_entity(
            morph=gs.morphs.ParameterizedRod(
                n_vertices=12,
                interval=0.01,
                pos=(0.445, 0.0, 0.215),
            ),
            material=material,
        )
        # A rod dropped across a fixed one, their pairs of edges found by the broadphase
        scene.add_entity(
            morph=gs.morphs.ParameterizedRod(
                n_vertices=12,
                interval=0.01,
                axis="y",
                pos=(-0.5, -0.055, 0.3),
                fixed=True,
            ),
            material=material,
        )
        rod_crossing = scene.add_entity(
            morph=gs.morphs.ParameterizedRod(
                n_vertices=12,
                interval=0.01,
                pos=(-0.555, 0.0, 0.3105),
            ),
            material=material,
        )
        # A light rod thrown onto an MPM block
        block = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, 0.05),
                size=(0.04, 0.04, 0.04),
            ),
            material=gs.materials.MPM.Elastic(
                E=1e4,
                rho=500.0,
            ),
        )
        rod_on_block = scene.add_entity(
            morph=gs.morphs.ParameterizedRod(
                n_vertices=6,
                interval=0.01,
                pos=(-0.025, 0.003, 0.077),
            ),
            material=gs.materials.Rod.Base(
                E=1e5,
                G=1e4,
                segment_mass=0.002,
                segment_radius=0.005,
                restitution=0.3,
            ),
        )
        scene.build(n_envs=n_envs)
        return scene, (rod_on_box, rod_crossing, rod_on_block), box, block

    rng = np.random.default_rng(0)
    # A velocity per environment for each rod, toward its box, rod or block
    vels_drift = ((0.3, 0.0, 0.0), (0.0, 0.0, -0.5), (0.1, 0.05, -1.0))
    vels = [
        torch.tensor(0.1 * rng.standard_normal((2, n_verts, 3)) + np.array(drift), dtype=gs.tc_float, device=gs.device)
        for n_verts, drift in zip((12, 12, 6), vels_drift)
    ]
    rods_weights = [
        torch.tensor(rng.standard_normal((n_verts, 3)), dtype=gs.tc_float, device=gs.device) for n_verts in (12, 12, 6)
    ]
    box_weights = torch.tensor(rng.standard_normal(3), dtype=gs.tc_float, device=gs.device)

    def rollout(scene, rods, box, block, rods_vel, block_weights):
        scene.reset()
        for rod, vel in zip(rods, rods_vel):
            rod.set_velocity(vel)
        for _ in range(n_steps):
            scene.step()
        loss = (box.get_pos() * box_weights).sum() + (block.get_particles_pos() * block_weights).sum()
        for rod, weights in zip(rods, rods_weights):
            loss = loss + (rod.get_verts_pos() * weights).sum()
        return loss, [rod.get_verts_pos().detach() for rod in rods]

    # The environments of a scene, which hold different inputs, step and reverse as the scenes of one environment do
    scene, rods, box, block = build_scene(n_envs=2)
    block_weights = torch.tensor(rng.standard_normal((block.n_particles, 3)), dtype=gs.tc_float, device=gs.device)
    vels_ad = [vel.clone().requires_grad_() for vel in vels]
    loss, rods_pos = rollout(scene, rods, box, block, vels_ad, block_weights)
    loss.backward()
    scene_single, rods_single, box_single, block_single = build_scene(n_envs=0)
    for i_b in range(2):
        vels_single = [vel[i_b].clone().requires_grad_() for vel in vels]
        loss, rods_pos_single = rollout(scene_single, rods_single, box_single, block_single, vels_single, block_weights)
        loss.backward()
        for pos, pos_single, vel_ad, vel_single in zip(rods_pos, rods_pos_single, vels_ad, vels_single):
            # The atomic sums of the contacts, of the rod-MPM transfers and of the rigid corrections may take another
            # order on GPU, and with fields the two scenes run kernels compiled for their own shapes, which the GPU
            # compiler may round differently. Both leave rounding in the positions and the gradients. The CPU runs the
            # sums in a fixed order
            if gs.backend == gs.cpu:
                assert_equal(pos_single, pos[i_b])
                assert_allclose(vel_single.grad, vel_ad.grad[i_b], tol=1e-15)
            else:
                assert_allclose(pos_single, pos[i_b], tol=1e-14)
                assert_allclose(vel_single.grad, vel_ad.grad[i_b], tol=5e-14)


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
@pytest.mark.parametrize(
    "mode",
    [
        "default",
        # Performance mode keeps the arrays in fields, whose adstack sizes the reverse pass bounds from the trip counts
        # of the loops
        pytest.param(
            "performance",
            marks=[pytest.mark.performance_mode(True), pytest.mark.use_deterministic_algorithms(False)],
        ),
    ],
)
def test_squeezed_neighbour_cover_grad_matches_fd(mode, backend, two_pad_gripper, ball_on_slide, show_viewer):
    n_steps = 30
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            substeps=5,
            gravity=(0.0, 0.0, 0.0),
            requires_grad=True,
        ),
        rod_options=gs.options.RodOptions(
            damping=0.0,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.3, 0.2),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    # A rod with fixed ends squeezed at its middle vertex by held pads, and a ball pushed up into the edge after that
    # vertex, under its point near the free vertex of the edge, which the squeezed vertex leaves to it (see
    # 'func_project_rod_rigid_normal' in legacy_coupler.py)
    gripper = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=two_pad_gripper,
            pos=(0.0, 0.0, 0.1),
        ),
        material=gs.materials.Rigid(
            needs_coup=True,
            coup_friction=0.6,
        ),
    )
    ball = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=ball_on_slide,
            pos=(0.017, 0.0, 0.085),
        ),
        material=gs.materials.Rigid(
            needs_coup=True,
            coup_friction=0.6,
        ),
    )
    rod = scene.add_entity(
        morph=gs.morphs.ParameterizedRod(
            n_vertices=7,
            interval=0.02,
            pos=(-0.06, 0.0, 0.1),
        ),
        material=gs.materials.Rod.Base(
            segment_mass=0.001,
            segment_radius=0.01,
        ),
    )
    scene.build()
    pads_dof = [gripper.get_joint(name).dofs_idx_local[0] for name in ("left_close", "right_close")]
    lift_dof = gripper.get_joint("lift").dofs_idx_local
    push_dof = ball.get_joint("push").dofs_idx_local
    gripper.set_dofs_kp([1e4], lift_dof)
    gripper.set_dofs_kv([150.0], lift_dof)

    rng = np.random.default_rng(2)
    weights = torch.tensor(rng.standard_normal((7, 3)), dtype=gs.tc_float, device=gs.device)
    inputs = dict(
        vel=torch.tensor(0.01 * rng.standard_normal((7, 3)), dtype=gs.tc_float, device=gs.device),
        push=torch.tensor([10.0], dtype=gs.tc_float, device=gs.device),
    )

    def rollout(vel, push):
        scene.reset()
        rod.set_verts_fixed(True, verts_idx_local=[0, 6])
        gripper.set_dofs_position(np.full(2, 0.005 - 1e-5), pads_dof)
        gripper.control_dofs_force([20.0, 20.0], pads_dof)
        gripper.control_dofs_position([0.0], lift_dof)
        ball.control_dofs_force(push, push_dof)
        rod.set_velocity(vel)
        for _ in range(n_steps):
            scene.step()
        return (rod.get_verts_pos() * weights).sum() + 10.0 * ball.get_pos()[2]

    inputs_ad = {name: value.clone().requires_grad_() for name, value in inputs.items()}
    rollout(**inputs_ad).backward()

    # Directional derivatives along a random direction, each with the step and the tolerance (relative to the finite
    # difference) its measured floor sets. A contact of the rollout switches between three and ten steps away along
    # each direction (under 3e-4 of the velocity and 1e-3 N of the push), which a finite difference crossing it misses.
    rng = np.random.default_rng(2)
    steps_and_tols = {"vel": (3e-5, 5e-9), "push": (1e-4, 2e-9)}
    for name, value in inputs.items():
        direction = torch.tensor(rng.standard_normal(value.shape), dtype=gs.tc_float, device=gs.device)
        eps, tol = steps_and_tols[name]
        with torch.no_grad():
            loss_plus = rollout(**{**inputs, name: value + eps * direction})
            loss_minus = rollout(**{**inputs, name: value - eps * direction})
        grad_fd = (loss_plus - loss_minus) / (2.0 * eps)
        grad_ad = (inputs_ad[name].grad * direction).sum()
        assert abs(grad_ad - grad_fd) <= tol * abs(grad_fd), name
