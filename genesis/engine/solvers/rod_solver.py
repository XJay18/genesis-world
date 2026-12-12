import functools
import inspect
import math
from collections.abc import Callable, Iterator
from enum import auto
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
import torch

import numba as nb

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rod_entity import RodEntity
from genesis.engine.render_context import (
    CONSTRAINT_COLOR,
    CONSTRAINT_POINT_RADIUS,
    ArrayRef,
    DynamicMesh,
    Points,
    ScopedRenderContext,
    SegmentationKeys,
    Shape,
)
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_vel_at_point
from genesis.engine.solvers.rigid.data import LinksState
from genesis.engine.state_change import StateChange, mutates
from genesis.grad.bridge import no_grad, register_custom_backward
from genesis.options.surfaces import Surface
from genesis.utils.data import ENVS, Config, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.geom import qd_transform_by_trans_quat
from genesis.utils.misc import broadcast_tensor, qd_from_torch, qd_isfinite, qd_to_torch, qd_zero_grad, tensor_to_array
from genesis.utils.simt import (
    CarryFreeSums,
    carry_free_sum_units,
    func_carry_free_sum_add,
    func_carry_free_sum_clear,
    func_carry_free_sum_read,
    requires_deterministic_accumulation,
)

from .base_solver import ErrorCode, GravityMixin, Solver, TimeBasedMixin

if TYPE_CHECKING:
    from genesis.engine.couplers import LegacyCoupler
    from genesis.engine.entities.base_entity import EntityDescription
    from genesis.engine.simulator import Simulator


class RodErrorCode(ErrorCode):
    """The error flags the rod solver writes in its errno (see 'Solver.register_errors')."""

    INVALID_VERTEX_NAN = auto()
    OVERFLOW_ROD_CANDIDATES = auto()
    # A vertex touching more links of the rigid geoms at once than it keeps contacts (see RodRigidContacts)
    OVERFLOW_ROD_RIGID_CONTACTS = auto()


# The rods, their vertices and edges, their hinges (the internal vertices joining two consecutive edges of a rod) and
# the pairs of edges tested for rod-rod contact
RODS = Size("rods")
ROD_VERTS = Size("rod_verts")
ROD_EDGES = Size("rod_edges")
ROD_HINGES = Size("rod_hinges")
# The capacity of the candidate pairs of edges of the broadphase, per environment, and the nodes of its hierarchy over
# the edges in heap order, the first being unused
ROD_EDGE_PAIRS = Size("rod_edge_pairs")
ROD_BVH_NODES = Size("rod_bvh_nodes")
# The subtrees of the hierarchy of the broadphase that its refit and its count of the slots take in parallel
ROD_BVH_SUBTREES = Size("rod_bvh_subtrees")
# The rigid links, of which the rods count their contacts, and the rigid geoms that need coupling, whose contacts with
# each vertex the rods search in parallel
ROD_RIGID_LINKS = Size("rod_rigid_links")
ROD_RIGID_GEOMS = Size("rod_rigid_geoms")

# The arrays of the rod-rod contacts, which a scene without any pair of edges to test never reads
ROD_CONTACTS = "rod_contacts"
# The arrays of the broadphase of the rod-rod contacts, which a scene whose possible pairs all fit the capacity never
# reads (see 'RodSolver.has_broadphase'), and the list of those pairs, which any other scene never reads
ROD_BROADPHASE = "rod_broadphase"
ROD_ALL_PAIRS = "rod_all_pairs"
# The arrays of the projection of the bending, which a scene whose rods all bend stably by their explicit force at the
# substep never reads (see 'RodConfig.has_bending_projection')
ROD_BENDING = "rod_bending"


class RodsInfo(Data, kind=DataKind.INFO, shape=(RODS,)):
    """The material of each rod: inextensibility and bending plasticity, and its edge count and closure, from which the
    broadphase reads the gap between two edges of the rod."""

    n_edges: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    is_loop: qd.Tensor = field(bool, kind=DataKind.CONSTANT)
    is_inextensible: qd.Tensor = field(bool)
    plastic_yield: qd.Tensor = field(float)
    plastic_creep: qd.Tensor = field(float)


class RodVertsInfo(Data, kind=DataKind.INFO, shape=(ROD_VERTS,)):
    """The topology, mass, radius, friction and restitution of each vertex of the rods, and the friction of its contacts
    with MPM materials."""

    rod_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    # The edges ending and starting at the vertex, -1 for none
    edges_idx: qd.Tensor = field((int, 2), kind=DataKind.CONSTANT)
    # The hinges centered on the previous vertex, on the vertex itself and on the next vertex, -1 for none, the vertex
    # being the last, middle and first vertex of each of them respectively
    hinges_idx: qd.Tensor = field((int, 3), kind=DataKind.CONSTANT)
    mass: qd.Tensor = field(float)
    radius: qd.Tensor = field(float)
    mu_s: qd.Tensor = field(float)
    mu_k: qd.Tensor = field(float)
    restitution: qd.Tensor = field(float)
    mpm_friction: qd.Tensor = field(float)


class RodEdgesInfo(Data, kind=DataKind.CONSTANT, shape=(ROD_EDGES,)):
    """The topology, rest length and twist inertia of each edge of the rods."""

    rod_idx: qd.Tensor = field(int)
    # The first and second vertex of the edge
    verts_idx: qd.Tensor = field((int, 2))
    # The hinges centered on the first and on the second vertex of the edge, -1 for none, the edge being the second and
    # first edge of each of them respectively
    hinges_idx: qd.Tensor = field((int, 2))
    rest_length: qd.Tensor = field(float)
    # The rotational inertia of the edge about its tangent, which the velocity update raises where the substep is too
    # long for it (see func_update_rod_velocities)
    twist_inertia: qd.Tensor = field(float, kind=DataKind.INFO)
    # The sum over the hinges of the edge of the polar moment of area of the rod over the rest length of the hinge,
    # pi r^4 / (2 l), which the twisting stiffness of the rod turns into the twisting stiffness the edge feels
    hinges_polar_moment: qd.Tensor = field(float, kind=DataKind.INFO)


class RodHingesInfo(Data, kind=DataKind.CONSTANT, shape=(ROD_HINGES,)):
    """The topology, the rest Voronoi length (mean rest length of its two edges) and the rest twist of each hinge of the
    rods."""

    verts_idx: qd.Tensor = field((int, 3))
    edges_idx: qd.Tensor = field((int, 2))
    rest_length: qd.Tensor = field(float)
    # The twist of the frames the rod is built with, at which its twisting energy is zero: none for an open rod, the
    # share of the holonomy of a loop its frames turn by at the hinge (see compute_rod_frames)
    rest_twist: qd.Tensor = field(float)


class RodInfo(Data):
    """The model of the rods, one struct per element type, and the constants of their integration."""

    rods: RodsInfo
    verts: RodVertsInfo
    edges: RodEdgesInfo
    hinges: RodHingesInfo
    # The pairs of edges tested for rod-rod contact when they all fit the capacity of the broadphase, the adjacent edges
    # of a rod left out
    edge_pairs_idx: qd.Tensor = field((int, 2), shape=(ROD_EDGE_PAIRS,), kind=DataKind.CONSTANT, labels=ROD_ALL_PAIRS)
    gravity: qd.Tensor = field((float, 3), shape=(ENVS,), kind=DataKind.INFO)
    substep_dt: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    # The factor of the inverse masses 'w' in the denominator of the first projection of the stretching of a substep (see
    # RodData and 'func_gather_stretching'). At 2 it shrinks the steps of the edges by ((1 + g) w + a) /
    # (2 (1 + g) w + a), to half at zero compliance where each vertex averages the corrections of its two edges, and the
    # projection contracts every mode of the stretch along a rod without reversing it, whatever the masses
    first_stretching_inv_mass_scale: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    # The edges of a rod closer than this many edges do not collide (see 'RodOptions.adjacent_gap'), and the margin of
    # the broadphase, how far the vertices of an environment may move over the projections of a substep before the
    # pairs outside of the candidates are tested (see 'kernel_project_rod_contacts')
    adjacent_gap: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    contact_margin: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    # The penetration of a rod-rod contact, over the sum of the radii of its edges, from which it counts in full at its
    # vertices, its weight in their counts rising from 0 at contact (see func_project_rod_edge_pair)
    contact_count_depth: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    # The number of leaves of the hierarchy of the broadphase, a power of two, and its depth
    n_bvh_leaves: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    bvh_depth: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    # The depth of the subtrees of the hierarchy of the broadphase, half of its depth rounded down (see RodBroadphase)
    bvh_subtree_depth: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    damping: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    angular_damping: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    EPS: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)


class RodsState(Data, kind=DataKind.STATE, shape=(RODS, ENVS)):
    """The stretching, bending and twisting stiffness of each rod in each environment, and its stretching damping.

    They are state rather than model parameters so that a rollout carries their gradient (see 'mutates').
    """

    stretching_stiffness: qd.Tensor = field(float, grad=True)
    bending_stiffness: qd.Tensor = field(float, grad=True)
    twisting_stiffness: qd.Tensor = field(float, grad=True)
    stretching_damping: qd.Tensor = field(float, grad=True)


class RodVertsState(Data, kind=DataKind.STATE, shape=(ROD_VERTS, ENVS)):
    """The position, velocity and constraints of each vertex of the rods in each environment, and the scratch of the
    projections and of the couplings.

    The projections of a substep each compute a correction per vertex from the positions they start from, applied
    once they are all computed, so that the result is independent of the order of the constraints. The constraints are
    state, so that a rollout attaching or releasing vertices midway stays differentiable (see 'mutates').
    """

    pos: qd.Tensor = field((float, 3), grad=True)
    vel: qd.Tensor = field((float, 3), grad=True)
    # A fixed vertex keeps its position at zero velocity, and its inverse mass is zero in every projection. A vertex
    # both fixed and constrained follows its constraint, and is at rest again once released from it. The order of the
    # two releases matters: unfixed first, then released, it flies on at the velocity of its link; released first, then
    # unfixed, it starts at rest.
    is_fixed: qd.Tensor = field(bool)
    # A constrained vertex follows its target, given in the frame of the rigid link 'link_idx', or in the world frame
    # for -1. Setting the constraint changes neither its position nor its velocity, which it keeps up to the next
    # substep. Every substep starts by moving it to the target placed by the pose the rigid solver reached for the end
    # of the substep, and the projections and the friction see it move with its link from there. It is placed at its
    # position at the start of the substep plus its displacement to the target, rounded at the scale of the larger of
    # its start and its target. It thus lands off the target by that rounding when it starts far from it, and exactly on
    # it when every coordinate of its start lies within a factor of two of that of the target (Sterbenz), as once it
    # follows its target, for every coordinate moving by less than half its size per substep. The jump of a vertex
    # attached to a target away from it is a displacement of its first substep, which the rod-rod friction and the
    # stretching damping see as a move. It moves at the velocity of the link at the target, at rest for a world-frame
    # target, which only the setter moves, and keeps that velocity once released, unless it is fixed. The velocity of
    # the link, rather than the move over the substep, keeps the jump out of its velocity. The setters of the velocity
    # and of the fixed vertices leave it unchanged.
    is_constrained: qd.Tensor = field(bool)
    link_idx: qd.Tensor = field(int)
    target_pos: qd.Tensor = field((float, 3), grad=True)
    # The position at the start of the substep, from which the reference frames are updated and the position at its end
    # is placed (see 'dp_substep'). Between two steps, it holds the position at the start of the last substep, or the
    # position of a vertex placed since by the build, a setter or a restore of the state (see
    # 'RodSolver.get_verts_substep_vel')
    pos_prev: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True)
    dp_stretching: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True)
    dp_contact: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, labels=ROD_CONTACTS)
    dp_friction: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, labels=ROD_CONTACTS)
    # The sum of the weights of the rod-rod contacts moving the vertex in the projection, over which they share their
    # moves of the vertex, each weighing its penetration over 'contact_count_depth' times the sum of its radii, up to 1
    # (see RodInfo and func_project_rod_edge_pair)
    n_contacts: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True, labels=ROD_CONTACTS)
    # The corrections of the contacts with the rigid geoms, summed over the contacts of the vertex (see
    # 'LegacyCoupler.project_rod_rigid_contacts'): the normal impulses, the correction of the overlap by the rod alone,
    # the friction impulses, and the move of the rod alone back to where its contacts stick (see 'RodRigidAnchors'),
    # the moves of the rod alone changing no velocity
    dp_rigid_normal: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, opt_in=True)
    dp_rigid_overlap: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, opt_in=True)
    dp_rigid_friction: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, opt_in=True)
    dp_rigid_stick: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, opt_in=True)
    # The rigid geom the vertex penetrated deepest at the latest substep of the step with a penetration, -1 for none
    contact_geom_idx: qd.Tensor = field(int, kind=DataKind.DERIVED, opt_in=True)
    # The position of the vertex when the broadphase ran, compared with the projections of the substep against its
    # margin (see 'kernel_project_rod_contacts')
    pos_broadphase: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, labels=ROD_BROADPHASE)
    # The patch of MPM material the vertex meets, gathered over the samples of its edges in contact, each sample
    # weighted by the weight of the vertex in it: its mass, momentum and mass-weighted outward normal, the inverse mass
    # of the patch seen by the vertex, and the impulse the vertex takes from it (see 'kernel_rod_mpm_gather' in
    # legacy_coupler.py)
    mpm_mass: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True, opt_in=True)
    mpm_momentum: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, opt_in=True)
    mpm_normal: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, opt_in=True)
    mpm_inv_mass: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True, opt_in=True)
    mpm_impulse: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, opt_in=True)
    # The corrections of the rod-rod contacts and of their friction, summed exactly over the contacts of each vertex,
    # slot 3 i_v + k holding component k of vertex i_v, emptied by the kernel adding to them and read into 'dp_contact'
    # and 'dp_friction' by the next one (see 'RodConfig.is_deterministic')
    dp_contact_sums: CarryFreeSums = field(kind=DataKind.SCRATCH)
    dp_friction_sums: CarryFreeSums = field(kind=DataKind.SCRATCH)
    # The number of rod-rod contacts whose friction moves the vertex at the substep, over which they share their moves
    # of the vertex (see func_edge_pair_shares), each counting 1, exactly in floating point whatever their order
    n_friction_contacts: qd.Tensor = field(float, kind=DataKind.SCRATCH, labels=ROD_CONTACTS)
    # The displacement of the vertex since the start of the substep, summed from the inertial step and the corrections,
    # all small, by every kernel that moves the vertex along with its position (the integration, the projections, the
    # friction, the rigid coupling). The velocity and the moves over the substep are read from it rather than from the
    # difference of two large positions, and the position at the end of the substep is placed from it (see
    # func_finalize_rod_positions)
    dp_substep: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True)
    # The weights of the rod-rod contacts of the vertex, summed in an order independent of the threads (up to their
    # truncation below the lowest unit), slot i_v holding vertex i_v, and read into 'n_contacts' before the contacts
    # share their moves (see 'RodConfig.is_deterministic')
    n_contacts_sums: CarryFreeSums = field(kind=DataKind.SCRATCH)
    # The corrections of the bending constraints of the three hinges of the vertex, of which it is the last, middle and
    # first vertex, as 'hinges_idx' in RodVertsInfo (see func_project_rod_bending)
    dp_bending: qd.Tensor = field(
        (float, 3), shape=(ROD_VERTS, 3, ENVS), kind=DataKind.SCRATCH, grad=True, labels=ROD_BENDING
    )


class RodEdgesState(Data, kind=DataKind.STATE, shape=(ROD_EDGES, ENVS)):
    """The twist angle, twist rate and reference frame of each edge of the rods in each environment, and their geometry.

    The reference frame (d1_ref, d2_ref) is orthonormal to the tangent of the edge and follows it by parallel transport.
    The material frame (d1, d2) is the reference frame rotated by the twist angle about the tangent.
    """

    theta: qd.Tensor = field(float, grad=True)
    omega: qd.Tensor = field(float, grad=True)
    d1_ref: qd.Tensor = field((float, 3), grad=True)
    d2_ref: qd.Tensor = field((float, 3), grad=True)
    length: qd.Tensor = field(float, kind=DataKind.DERIVED, grad=True)
    tangent: qd.Tensor = field((float, 3), kind=DataKind.DERIVED, grad=True)
    d1: qd.Tensor = field((float, 3), kind=DataKind.DERIVED, grad=True)
    d2: qd.Tensor = field((float, 3), kind=DataKind.DERIVED, grad=True)
    # The gradient of the stretching energy of the edge of an inextensible rod with respect to the position of its
    # second vertex, the opposite of the one with respect to its first vertex, zero for an extensible rod, whose
    # stretching the projections resolve (see func_gather_stretching)
    stretching_force: qd.Tensor = field((float, 3), kind=DataKind.DERIVED, grad=True)
    stretching_energy: qd.Tensor = field(float, kind=DataKind.DERIVED)
    d1_ref_next: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True)
    d2_ref_next: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True)
    # The Lagrange multiplier of the stretching constraint of the edge (in kg m, the change of momentum times the
    # substep), summed over the projections of the substep, and the step of it the last projection computed, which the
    # next one adds before computing its own (see func_gather_stretching)
    stretching_multiplier: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True)
    stretching_multiplier_delta: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True)


class RodHingesState(Data, kind=DataKind.STATE, shape=(ROD_HINGES, ENVS)):
    """The rest curvature of each hinge of the rods in each environment, which bending plasticity moves, and the
    curvature, twist, energies and forces of the hinge.

    The rest curvature is given in the material frame of each of the two edges of the hinge, the first and the second
    (see 'func_compute_rod_forces').
    """

    kappa_rest: qd.Tensor = field((float, 2), shape=(ROD_HINGES, 2, ENVS), grad=True)
    kappa_rest_next: qd.Tensor = field((float, 2), shape=(ROD_HINGES, 2, ENVS), kind=DataKind.SCRATCH, grad=True)
    # The curvature binormal and the twist of the hinge
    kb: qd.Tensor = field((float, 3), kind=DataKind.DERIVED, grad=True)
    twist: qd.Tensor = field(float, kind=DataKind.DERIVED, grad=True)
    # The gradient of the bending and twisting energies of the hinge with respect to the positions of its three
    # vertices, and to the twist angles of its two edges
    verts_force: qd.Tensor = field((float, 3), shape=(ROD_HINGES, 3, ENVS), kind=DataKind.DERIVED, grad=True)
    edges_torque: qd.Tensor = field(float, shape=(ROD_HINGES, 2, ENVS), kind=DataKind.DERIVED, grad=True)
    bending_energy: qd.Tensor = field(float, kind=DataKind.DERIVED)
    twisting_energy: qd.Tensor = field(float, kind=DataKind.DERIVED)
    # The multipliers of the bending constraints of the two sides of the hinge where the projections resolve the
    # bending (see func_project_rod_bending), in kg m^2 (an energy times the squared substep): slots 0 and 1 hold them
    # summed over the projections of the substep, slots 2 and 3 the steps the last projection computed, and slot 4 the
    # steps of the twist angles of the two edges these steps ask. They share one array because each array costs SNodes
    # in the field pass, whose trees are capped in size
    bending_multipliers: qd.Tensor = field(
        (float, 2), shape=(ROD_HINGES, 5, ENVS), kind=DataKind.SCRATCH, grad=True, labels=ROD_BENDING
    )


class RodEdgePairsState(Data, kind=DataKind.SCRATCH, shape=(ROD_EDGE_PAIRS, ENVS)):
    """The candidate pairs of edges of the broadphase in each environment, and the contact normal and normal impulse of
    each candidate over the substep, which bound its friction.

    The broadphase (see 'kernel_update_rod_contact_candidates') writes the candidates once per substep, the slots of an
    environment sorted by increasing first edge, then by increasing second edge. A pair outside of them that comes
    into contact later in the substep claims a slot past them (see 'func_project_rod_contacts').
    """

    # The first and the second edge of the candidate, by increasing index, (-1, -1) for a slot that no pair holds
    edges_idx: qd.Tensor = field((int, 2), labels=ROD_BROADPHASE)
    # The normal of the last projection of the substep where the pair penetrates, and the normal impulse the pair asked
    # over the projections (in kg m, the change of momentum times the substep), each projection asking the whole
    # penetration it sees (see 'func_project_rod_edge_pair')
    normal: qd.Tensor = field((float, 3), grad=True, labels=ROD_CONTACTS)
    impulse_normal: qd.Tensor = field(float, grad=True, labels=ROD_CONTACTS)
    # The projection of the substep at which a pair outside of the candidates claimed the slot, -1 for a slot of the
    # candidates or a free one, the slot counting the projections of the pair from it
    iter_claimed: qd.Tensor = field(int, labels=ROD_BROADPHASE)


class RodBroadphase(Data, kind=DataKind.SCRATCH):
    """The hierarchy of bounding boxes of the edges of the rods in each environment and the candidate counts its queries
    find, rebuilt once per substep (see 'kernel_update_rod_contact_candidates').

    The hierarchy is a perfect binary tree over the edges in their index order, consecutive edges of a rod being close
    in space, so that it needs no sort: the children of node i are the nodes 2 * i and 2 * i + 1 and the leaf of edge
    i_e is node n_leaves + i_e, the leaves past the last edge being empty boxes.
    """

    nodes_min: qd.Tensor = field((float, 3), shape=(ROD_BVH_NODES, ENVS), labels=ROD_BROADPHASE)
    nodes_max: qd.Tensor = field((float, 3), shape=(ROD_BVH_NODES, ENVS), labels=ROD_BROADPHASE)
    # The candidate count of each edge, the pairs it starts, and the slot of its first candidate counted from the first
    # slot of the edges of its subtree
    edges_n_candidates: qd.Tensor = field(int, shape=(ROD_EDGES, ENVS), labels=ROD_BROADPHASE)
    edges_candidates_start: qd.Tensor = field(int, shape=(ROD_EDGES, ENVS), labels=ROD_BROADPHASE)
    # The candidate count of the edges of each subtree, and the slot of their first candidate
    subtrees_n_candidates: qd.Tensor = field(int, shape=(ROD_BVH_SUBTREES, ENVS), labels=ROD_BROADPHASE)
    subtrees_candidates_start: qd.Tensor = field(int, shape=(ROD_BVH_SUBTREES, ENVS), labels=ROD_BROADPHASE)
    # The number of candidates in each environment, which may exceed the capacity (see OVERFLOW_ROD_CANDIDATES)
    n_candidates: qd.Tensor = field(int, shape=(ENVS,), labels=ROD_BROADPHASE)
    # Whether a vertex of the environment moved further than half of the margin since the broadphase ran
    is_stale: qd.Tensor = field(bool, shape=(ENVS,), labels=ROD_BROADPHASE)
    # The number of environments the loop over the pairs outside of the candidates runs over, zero until a vertex of any
    # environment moved past the margin, which spares that loop (see 'kernel_project_rod_contacts')
    n_envs_fallback: qd.Tensor = field(int, shape=(), labels=ROD_BROADPHASE)


# The most contacts with the rigid geoms a vertex of the rods takes, about one per link (see 'RodRigidContacts')
ROD_RIGID_CONTACTS_PER_VERT = 4


class RodRigidContacts(Data, kind=DataKind.SCRATCH, shape=(ROD_VERTS, ROD_RIGID_CONTACTS_PER_VERT, ENVS)):
    """The contacts of each free vertex of the rods with the rigid geoms that need coupling in each environment, found
    once per substep (see 'kernel_project_rod_rigid_normal' in legacy_coupler.py).

    A vertex has one contact with each link it touches, on one of its geoms: the sphere of the vertex where it touches a
    geom of the link, the geom it sinks deepest into, and otherwise, of the deepest points of the capsules of its two
    edges in the geoms of the link, the one pressing the vertex deepest, its penetration weighted by the weight of the
    vertex in its point along the edge. Another geom of the link adds a contact, chosen among the geoms left the same
    way, where the move of the vertex out of the contacts kept with the link along their normals leaves it pressed into
    that geom: its weighted penetration exceeds the one of each of them times the cosine of their normals, as for the
    two walls of a groove narrower than the rod. The pieces of a link pressing a vertex from one side (the convex parts
    of a concave mesh, boxes side by side) thus make one contact, and a link of one geom the contact of the vertex with
    that geom. A point inside an edge is a contact of the vertices of the edge whose spheres miss the link, each
    resolving its share of it (see 'func_rod_rigid_contact_share' in legacy_coupler.py), and no vertex owns it. A vertex
    keeps its first contacts, the links in their order, then the added ones while it has room. A vertex touching more
    links than it has room for raises OVERFLOW_ROD_RIGID_CONTACTS (see RodErrorCode). An added contact without room is
    dropped instead: the vertex can then stay inside that geom by up to its penetration, the contacts kept with the link
    pushing it out of the others alone.
    """

    n_contacts: qd.Tensor = field(int, shape=(ROD_VERTS, ENVS))
    # The contacts of the rods with each link, which share its motion in the normal impulses, each counted by the
    # weight of its vertex in its point, so that a point inside an edge counts once
    links_contacts_weight: qd.Tensor = field(float, shape=(ROD_RIGID_LINKS, ENVS))
    geom_idx: qd.Tensor = field(int)
    # The vertices of the edge of the point, the vertex twice for its sphere, and the parameter of the point along it,
    # which give the weight of the vertex in the point
    verts_idx: qd.Tensor = field((int, 2))
    t: qd.Tensor = field(float, grad=True)
    # The outward normal of the geom, the penetration (for a point inside an edge, beyond the depth its contact sets in
    # at, see 'func_rod_rigid_contact' in legacy_coupler.py), and the penetration at the start of the substep, the
    # penetration less the approach of the point to the geom over the substep, zero if they were apart
    normal: qd.Tensor = field((float, 3), grad=True)
    penetration: qd.Tensor = field(float, grad=True)
    penetration_start: qd.Tensor = field(float, grad=True)
    # The bound of the inverse mass of the link of the geom at the point along the normal
    inv_mass_link: qd.Tensor = field(float, grad=True)
    # The point of the geom the vertex sticks to, moved with its link to the end of the substep (see 'RodRigidAnchors')
    anchor: qd.Tensor = field((float, 3), grad=True)
    # The normal impulse of the contact over the substep (in kg m, the change of momentum times the substep), and the
    # one of its share of the move of the rod alone out of the geoms, which bound the friction of the contact
    impulse_normal: qd.Tensor = field(float, grad=True)
    impulse_overlap: qd.Tensor = field(float, grad=True)
    # The contacts of the rods with each link, which share its motion in the friction impulses, each vertex counted once
    links_n_contacts: qd.Tensor = field(int, shape=(ROD_RIGID_LINKS, ENVS))
    # The weights of the contacts of each link summed exactly, which its contacts read into 'links_contacts_weight' once
    # every contact added its weight (see 'RodConfig.is_deterministic')
    links_contacts_weight_sums: CarryFreeSums
    # The end of the edge of a point inside an edge, 0 or 1 along it, which the search found deeper and from whose depth
    # the penetration counts (see 'func_rod_rigid_contact' in legacy_coupler.py)
    t_end: qd.Tensor = field(float)
    # The inverse inertia of each link that is the root of a free joint, about its root COM in the world frame (angular
    # rows first), through the active rows of the last constraint solve of the rigid solver touching its dofs, every
    # other dof held, which its contacts read in place of the bound of its inverse mass. It carries no gradient (see
    # 'func_rod_rigid_links_response' in legacy_coupler.py)
    links_inv_inertia: qd.Tensor = field((float, (6, 6)), shape=(ROD_RIGID_LINKS, ENVS))


class RodRigidSlots(Data, kind=DataKind.SCRATCH, shape=(ROD_VERTS, ROD_RIGID_GEOMS, 3, ENVS)):
    """The points of the two edges and of the sphere of each free vertex of the rods in each rigid geom near it that
    needs coupling, in each environment, found once per substep in parallel, of which each vertex keeps one contact per
    link (see 'kernel_project_rod_rigid_normal' in legacy_coupler.py).

    The search only compares values, so its parameters carry no gradient: the contacts kept are evaluated again at them
    (see RodRigidContacts).
    """

    # The rigid geoms that need coupling, in their order, those of a link consecutive, which the contacts of a vertex
    # with the link rely on (see 'RodRigidContacts')
    geoms_idx: qd.Tensor = field(int, shape=(ROD_RIGID_GEOMS,), kind=DataKind.CONSTANT)
    # Whether the geom may reach the capsules of the edges of the vertex (see 'func_is_geom_near_rod_vertex' in
    # legacy_coupler.py), the slots being searched only then
    is_near: qd.Tensor = field(bool, shape=(ROD_VERTS, ROD_RIGID_GEOMS, ENVS))
    # The near geoms of each vertex (their indices among the geoms that need coupling) in the first entries of its
    # list, in any order, and their count, the largest count over the vertices bounding the loop over the slots. The
    # list holds every geom that needs coupling, and the slots of a geom go to its own entries whatever its place in
    # the list, so that the order the threads fill it in changes no result
    near_geoms_idx: qd.Tensor = field(int, shape=(ROD_VERTS, ROD_RIGID_GEOMS, ENVS))
    n_near_geoms: qd.Tensor = field(int, shape=(ROD_VERTS, ENVS))
    n_near_geoms_max: qd.Tensor = field(int, shape=())
    # The parameter of the point along the edge of the slot (the edges ending and starting at the vertex, then its
    # sphere), the end of the edge its penetration counts from (see 'RodRigidContacts.t_end'), and the penetration, a
    # contact where positive
    t: qd.Tensor = field(float)
    t_end: qd.Tensor = field(float)
    penetration: qd.Tensor = field(float)
    # The outward normal of the geom at the point of the slot, which decides whether a geom adds a contact with its
    # link (see 'RodRigidContacts')
    normal: qd.Tensor = field((float, 3))


class RodRigidAnchors(Data, kind=DataKind.STATE, shape=(ROD_VERTS, ROD_RIGID_CONTACTS_PER_VERT, ENVS)):
    """The points of the rigid geoms the contacts of each free vertex of the rods stick to in each environment, from one
    substep to the next (see 'kernel_project_rod_rigid_friction' in legacy_coupler.py).

    The contact of a vertex with a link sticks to the point of the link the vertex was at when it last slid or
    started touching the link, so that the friction cancels the slip it accumulates while it sticks, and not only that
    of the last substep. The contact of the vertex with the same geom at a later substep takes it over, and otherwise
    a contact with another geom of the same link, whether its point is the sphere of the vertex or a point of either
    of its edges: the anchor stays with the link as the contact moves from one of its geoms to another.
    """

    n_anchors: qd.Tensor = field(int, shape=(ROD_VERTS, ENVS))
    geom_idx: qd.Tensor = field(int)
    # The point in the frame of the link of the geom
    pos: qd.Tensor = field((float, 3), grad=True)


class RodState(Data):
    """The state of the rods, one struct per element type."""

    rods: RodsState
    verts: RodVertsState
    edges: RodEdgesState
    hinges: RodHingesState
    edge_pairs: RodEdgePairsState
    broadphase: RodBroadphase
    rigid_contacts: RodRigidContacts = field(opt_in=True)
    rigid_anchors: RodRigidAnchors = field(opt_in=True)
    rigid_slots: RodRigidSlots = field(opt_in=True)


class RodData(Data):
    """Every array of the rod solver, allocated from the solver once its scene is built."""

    rod_info: RodInfo
    rod_state: RodState
    errno: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.STATE)

    def __init__(self, solver):
        options = solver._options
        super().__init__(
            sizes=dict(
                envs=solver.n_envs_,
                rods=solver.n_rods,
                rod_verts=solver.n_verts,
                rod_edges=solver.n_edges,
                rod_hinges=solver.n_hinges,
                rod_edge_pairs=solver.n_edge_pair_candidates,
                rod_bvh_nodes=2 * solver.n_bvh_leaves,
                rod_bvh_subtrees=solver.n_bvh_leaves >> solver._bvh_subtree_depth,
                rod_rigid_links=solver.sim.rigid_solver.n_links,
                rod_rigid_geoms=len(solver._rigid_geoms_idx),
                rod_state=dict(
                    verts=dict(
                        dp_contact_sums=dict(
                            carry_free_sum_slots=3 * solver.n_verts,
                            carry_free_sum_bins=len(solver._verts_sums_units),
                        ),
                        dp_friction_sums=dict(
                            carry_free_sum_slots=3 * solver.n_verts,
                            carry_free_sum_bins=len(solver._verts_sums_units),
                        ),
                        n_contacts_sums=dict(
                            carry_free_sum_slots=solver.n_verts,
                            carry_free_sum_bins=len(solver._counts_sums_units),
                        ),
                    ),
                    rigid_contacts=dict(
                        links_contacts_weight_sums=dict(
                            carry_free_sum_slots=solver.sim.rigid_solver.n_links,
                            carry_free_sum_bins=len(solver._links_sums_units),
                        )
                    ),
                ),
            ),
            values=dict(
                rod_info=dict(
                    substep_dt=solver._substep_dt,
                    # A projection of the stretching moves each vertex by the full corrections of both its edges, which
                    # overshoots the mode of the stretch alternating along a rod and reverses it. An odd count of them
                    # leaves that mode reversed at the end of a substep and an even count returns it as it was, a mode
                    # that nothing damps either way, which the forces on the rod (a moving constrained vertex) grow
                    # until an edge collapses. This is past the stability of the rods wherever the projections leave
                    # much of the mode (an inextensible rod, a stiff extensible one at a long substep). The first
                    # projection of every substep takes the factor 2, which contracts every mode without reversing it
                    # (see RodInfo).
                    first_stretching_inv_mass_scale=2.0,
                    damping=options.damping,
                    angular_damping=options.angular_damping,
                    EPS=gs.EPS,
                    adjacent_gap=options.adjacent_gap,
                    contact_margin=solver.contact_margin,
                    contact_count_depth=0.01,
                    n_bvh_leaves=solver.n_bvh_leaves,
                    bvh_depth=solver.bvh_depth,
                    bvh_subtree_depth=solver._bvh_subtree_depth,
                )
            ),
            unused={
                ROD_CONTACTS: solver.n_edge_pairs == 0,
                ROD_BROADPHASE: not solver.has_broadphase,
                ROD_ALL_PAIRS: solver.has_broadphase or solver.n_edge_pairs == 0,
                ROD_BENDING: not solver.rod_config.has_bending_projection,
                # The exact sums of the contacts, which a scene without deterministic algorithms never reads
                (
                    RodData.rod_state.verts.dp_contact_sums,
                    RodData.rod_state.verts.dp_friction_sums,
                    RodData.rod_state.verts.n_contacts_sums,
                ): not (solver.rod_config.is_deterministic and solver.n_edge_pairs > 0),
                RodData.rod_state.rigid_contacts.links_contacts_weight_sums: not solver.rod_config.is_deterministic,
            },
            requires_grad=solver._requires_grad,
        )


class RodConfig(Config):
    """The compile-time configuration of the kernels of the rod solver."""

    # Whether some pairs of edges can collide, which the rod-rod contacts then test (see 'RodSolver.n_edge_pairs')
    has_edge_pairs: bool
    # Whether the pairs of edges tested come from the broadphase rather than from the list of all of them (see
    # 'RodSolver.has_broadphase')
    has_broadphase: bool
    # Whether the rods collide with the rigid geoms that need coupling, whose projection then ends each substep (see
    # 'LegacyCoupler.project_rod_rigid_contacts')
    has_rigid_contacts: bool
    # The contacts with the rigid geoms a vertex takes at most, which the kernels of the coupling unroll (see
    # ROD_RIGID_CONTACTS_PER_VERT)
    n_rigid_contacts_per_vert: int
    # Whether the contacts sum their corrections and impulses in an order independent of the threads, with
    # `use_deterministic_algorithms` (see 'dp_contact_sums' in RodVertsState and kernel_project_rod_contacts)
    is_deterministic: bool
    # Whether some rod would bend unstably by its explicit force at the substep, so that the projections resolve the
    # bending of all the rods, and the number of colors of the hinges in that projection (see func_bending_color)
    has_bending_projection: bool
    n_bending_colors: int


@functools.cache
def _rod_config_with_atomic_sums(rod_config: RodConfig) -> RodConfig:
    """Return the rod config whose contacts sum through atomics, the same config without `is_deterministic`."""
    config = {key: value for key, value in vars(rod_config).items() if not key.startswith("_")}
    return RodConfig(**{**config, "is_deterministic": False})


def reversed_with_atomic_sums(kernel: Callable) -> Callable:
    """
    Declare that the launches of a kernel taking the rod config are reversed by its own autodiff, with the sums of the
    contacts through atomics.

    With `is_deterministic` (see RodConfig), the kernel adds terms to carry-free sums or takes them, whose integer bins
    carry no gradient. The reversal runs the variant of the config without it, which computes the same values from the
    same arrays through atomics, the reversal of an atomic sum reading the adjoint of each term in its own thread. The
    tag goes above the kernel decorator.
    """
    i_config = list(inspect.signature(kernel.fn).parameters).index("rod_config")

    def backward(*args):
        kernel.grad(*args[:i_config], _rod_config_with_atomic_sums(args[i_config]), *args[i_config + 1 :])

    return register_custom_backward(backward, kernel_autodiff=True)(kernel)


@qd.func
def func_is_free(i_v: int, i_b: int, rod_state: RodState) -> bool:
    """Whether a vertex of the rods moves under the dynamics, neither fixed nor constrained to a target."""
    return not rod_state.verts.is_fixed[i_v, i_b] and not rod_state.verts.is_constrained[i_v, i_b]


@qd.func
def func_inverse_mass(i_v: int, i_b: int, rod_state: RodState, rod_info: RodInfo) -> float:
    """Return the inverse mass of a vertex of the rods, zero for a fixed or constrained vertex, which keeps its position
    through every projection and every collision."""
    inv_mass = gs.qd_float(0.0)
    if func_is_free(i_v, i_b, rod_state):
        inv_mass = 1.0 / rod_info.verts.mass[i_v]
    return inv_mass


@qd.func
def func_read_verts_sums(i_v: int, i_b: int, sums: CarryFreeSums) -> qd.types.vector(3):
    """Return the vector a vertex of the rods summed exactly in its three slots of carry-free sums."""
    value = qd.Vector.zero(gs.qd_float, 3)
    # A runtime loop over the components keeps a single inlined copy of the bin reads
    for k in range(3):
        value[k] = func_carry_free_sum_read(3 * i_v + k, i_b, sums)
    return value


@qd.func
def func_clear_verts_sums(i_v: int, i_b: int, sums: CarryFreeSums):
    """Empty the three slots of carry-free sums of a vertex of the rods for the next sum."""
    for k in range(3):
        func_carry_free_sum_clear(3 * i_v + k, i_b, sums)


@qd.func
def func_add_edge_pair_sums(
    i_b: int,
    verts_idx: qd.types.vector(4, dtype=qd.i32),
    impulse: qd.types.vector(3),
    weights: qd.types.vector(4),
    inv_masses: qd.types.vector(4),
    sums: CarryFreeSums,
):
    """Add the moves of the four vertices of a pair of edges in contact to their slots of carry-free sums.

    Each vertex moves by its inverse mass times its weight in its closest point times the impulse, the vertices of the
    second edge by the opposite impulse. A vertex that does not move, of zero inverse mass or weight, adds nothing,
    which leaves its slots empty where it takes part in no contact (see 'n_contacts' in RodVertsState).
    """
    # A runtime loop over the vertices and components keeps a single inlined copy of the bin updates
    for i_t in range(12):
        i_c_v = i_t // 3
        i_v = verts_idx[i_c_v]
        sign = qd.select(i_c_v < 2, 1.0, -1.0)
        if inv_masses[i_c_v] * weights[i_c_v] > 0.0:
            func_carry_free_sum_add(
                3 * i_v + i_t % 3, i_b, sign * inv_masses[i_c_v] * weights[i_c_v] * impulse[i_t % 3], sums
            )


@qd.func
def func_edge_pair_counting_verts(
    weights: qd.types.vector(4),
    inv_masses: qd.types.vector(4),
    is_t_held: bool,
    is_u_held: bool,
) -> qd.types.vector(4, dtype=qd.i32):
    """Return which of the four vertices of a pair of edges in contact count the contact, 1 for each that does.

    A vertex counts the contact where it moves, with a nonzero inverse mass and weight in its closest point. A vertex
    of zero weight at a parameter on the interior side of its end counts it too: its weight grows on the side whose
    derivative the closest points take (see func_closest_points_of_edges).
    """
    is_counted = qd.Vector.zero(gs.qd_int, 4)
    for i_c_v in qd.static(range(4)):
        is_end_held = is_t_held
        if qd.static(i_c_v >= 2):
            is_end_held = is_u_held
        if inv_masses[i_c_v] > 0.0 and (weights[i_c_v] > 0.0 or not is_end_held):
            is_counted[i_c_v] = 1
    return is_counted


@qd.func
def func_edge_pair_shares(
    i_b: int,
    verts_idx: qd.types.vector(4, dtype=qd.i32),
    weights: qd.types.vector(4),
    weight_count: float,
    n_contacts: qd.Tensor,
) -> qd.types.vector(4):
    """Return the shares of the four vertices of a pair of edges in contact in the impulse the pair asks alone, the
    impulse resolving its penetration or its slip as if no other contact moved its vertices.

    The contacts of a projection compute their impulses at once. A vertex takes the share its weight in its closest
    point gives it times the weight of the contact in its count over the sum n of the weights of its contacts, so that
    its contacts move it by their weighted average rather than by their sum, and do not push it further than each asks.
    A contact of weight 1 in a vertex taking part in n of them takes an n-th. A contact alone at its vertex takes its
    whole share whatever its weight, and the weight of a contact entering the count from 0 changes the shares of the
    others smoothly (see func_project_rod_edge_pair). The shares of the vertices of each edge are then scaled to the
    same sum, the smaller of the two edges' sums, so that the two edges take opposite impulses whatever the counts of
    their vertices and the contacts conserve the momentum of the rods. Neither edge moves further than its own shares
    ask. `n_contacts` holds the counts of the vertices (see func_edge_pair_counting_verts): a vertex counting no
    contact, as an immovable one, takes its whole share. The friction counts its contacts with weight 1.
    """
    shares = qd.Vector(
        [
            weight_count * weights[0] / qd.max(n_contacts[verts_idx[0], i_b], weight_count),
            weight_count * weights[1] / qd.max(n_contacts[verts_idx[1], i_b], weight_count),
            weight_count * weights[2] / qd.max(n_contacts[verts_idx[2], i_b], weight_count),
            weight_count * weights[3] / qd.max(n_contacts[verts_idx[3], i_b], weight_count),
        ],
        dt=gs.qd_float,
    )
    shares_sum_a = shares[0] + shares[1]
    shares_sum_b = shares[2] + shares[3]
    shares_sum = qd.min(shares_sum_a, shares_sum_b)
    return qd.Vector(
        [
            shares[0] * shares_sum / shares_sum_a,
            shares[1] * shares_sum / shares_sum_a,
            shares[2] * shares_sum / shares_sum_b,
            shares[3] * shares_sum / shares_sum_b,
        ],
        dt=gs.qd_float,
    )


@qd.func
def func_last_projection_correction(
    i_v: int, i_b: int, rod_state: RodState, rod_config: qd.template()
) -> qd.types.vector(3):
    """Return the correction of the position of a vertex the last projection of the rods computed and left to apply:
    the one of the rod-rod contacts, summed over the contacts moving the vertex, where pairs of edges are tested, the
    one of the stretching otherwise, plus those of the bending before it where the projections resolve the bending
    (see func_stretching_and_bending_correction).

    The projections of a substep chain their kernels, each applying the correction of the previous one before computing
    its own (see 'kernel_project_rod_stretching'). With `is_deterministic` (see RodConfig), the contacts left their
    corrections in carry-free sums, which the vertex reads into 'dp_contact' here, the kernel applying them being the
    only one to read them.
    """
    if qd.static(rod_config.has_edge_pairs):
        if qd.static(rod_config.is_deterministic):
            # A vertex moved by no contact holds empty sums and keeps its zero correction (see func_add_edge_pair_sums)
            if rod_state.verts.n_contacts[i_v, i_b] > 0:
                rod_state.verts.dp_contact[i_v, i_b] = func_read_verts_sums(i_v, i_b, rod_state.verts.dp_contact_sums)
    return func_taken_projection_correction(i_v, i_b, rod_state, rod_config)


@qd.func
def func_taken_projection_correction(
    i_v: int, i_b: int, rod_state: RodState, rod_config: qd.template()
) -> qd.types.vector(3):
    """Return the correction of the position of a vertex the last projection left, its carry-free sums already read
    (see func_last_projection_correction)."""
    dp = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(rod_config.has_edge_pairs):
        dp = rod_state.verts.dp_contact[i_v, i_b]
    else:
        dp = func_stretching_and_bending_correction(i_v, i_b, rod_state, rod_config)
    return dp


@qd.func
def func_stretching_and_bending_correction(
    i_v: int, i_b: int, rod_state: RodState, rod_config: qd.template()
) -> qd.types.vector(3):
    """Return the correction of the position of a vertex that the last projection computed.

    It sums the corrections of the stretching constraints with those of the bending constraints before them where the
    projections resolve the bending (see func_project_rod_bending).
    """
    dp = rod_state.verts.dp_stretching[i_v, i_b]
    if qd.static(rod_config.has_bending_projection):
        for i_slot in qd.static(range(3)):
            dp = dp + rod_state.verts.dp_bending[i_v, i_slot, i_b]
    return dp


@qd.func
def func_friction_correction(i_v: int, i_b: int, rod_state: RodState, rod_config: qd.template()) -> qd.types.vector(3):
    """Return the correction of the position of a vertex the rods computed last and left to apply.

    Where pairs of edges are tested, it is the friction of the rod-rod contacts, summed over the contacts whose friction
    moves the vertex (see func_project_rod_friction), read from its carry-free sums with `is_deterministic`.
    Otherwise it is the correction of the last projection (see func_last_projection_correction).
    """
    dp = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(rod_config.has_edge_pairs):
        if qd.static(rod_config.is_deterministic):
            # A vertex moved by no friction holds empty sums and keeps its zero correction
            if rod_state.verts.n_friction_contacts[i_v, i_b] > 0:
                rod_state.verts.dp_friction[i_v, i_b] = func_read_verts_sums(i_v, i_b, rod_state.verts.dp_friction_sums)
        dp = rod_state.verts.dp_friction[i_v, i_b]
    else:
        dp = func_last_projection_correction(i_v, i_b, rod_state, rod_config)
    return dp


@nb.jit(nopython=True, cache=True)
def compute_rod_frames(
    tangents: np.ndarray, lengths: np.ndarray, is_loop: bool, eps: float
) -> tuple[np.ndarray, float]:
    """
    Return the first director of a frame of each edge of a rod, carried from edge to edge by parallel transport, and the
    holonomy of a loop.

    The frame of the first edge is perpendicular to its tangent, along the axis least aligned with it. For a loop, the
    rotation the transport around the loop accumulates (its holonomy) is spread over the edges in proportion to the
    length along the loop, 'lengths' being the lengths of the edges: the frame closes on itself, turning at each hinge
    by the holonomy times the Voronoi length of the hinge over the length of the loop, the same angle per unit length.
    The holonomy is zero for an open rod, and exactly zero for a loop in a coordinate plane, whose frames keep an exact
    zero component.
    """
    n_edges = tangents.shape[0]
    holonomy = 0.0
    d1 = np.zeros_like(tangents)
    t0 = tangents[0]
    axis = np.zeros(3)
    axis[np.argmin(np.abs(t0))] = 1.0
    d1_first = np.cross(t0, axis)
    d1[0] = d1_first / np.linalg.norm(d1_first)
    for i_e in range(1, n_edges + (1 if is_loop else 0)):
        t_prev, t_next = tangents[i_e - 1], tangents[i_e % n_edges]
        v = d1[i_e - 1]
        sin_axis = np.cross(t_prev, t_next)
        cos_angle = np.dot(t_prev, t_next)
        if abs(1.0 + cos_angle) > eps:
            v = cos_angle * v + np.cross(sin_axis, v) + (np.dot(sin_axis, v) / (1.0 + cos_angle)) * sin_axis
        if i_e < n_edges:
            d1[i_e] = v
        else:
            # The holonomy: the signed angle about the first tangent from the director transported around the loop to
            # the one the loop started from
            sin_holonomy = min(max(np.dot(np.cross(v, d1[0]), t0), -1.0), 1.0)
            cos_holonomy = min(max(np.dot(v, d1[0]), -1.0), 1.0)
            holonomy = math.atan2(sin_holonomy, cos_holonomy)
            # The length along the loop from the middle of the first edge to the middle of each edge, the sum of the
            # Voronoi lengths of the hinges in between
            length_along, length_loop = 0.0, lengths.sum()
            for i_c in range(1, n_edges):
                length_along += 0.5 * (lengths[i_c - 1] + lengths[i_c])
                angle = holonomy * length_along / length_loop
                d2 = np.cross(tangents[i_c], d1[i_c])
                d1[i_c] = math.cos(angle) * d1[i_c] + math.sin(angle) * d2
    return d1, holonomy


@qd.func
def func_parallel_transport(
    t_from: qd.types.vector(3), t_to: qd.types.vector(3), v: qd.types.vector(3), eps: float
) -> qd.types.vector(3):
    """Transport a vector from the unit tangent 't_from' to the unit tangent 't_to' by the rotation between them.

    The rotation is the identity for equal tangents, by the formula itself, which keeps it differentiable there. It is
    undefined for opposite tangents, which leave the vector as it is.
    """
    sin_axis = t_from.cross(t_to)
    cos_angle = t_from.dot(t_to)
    v_to = v
    if qd.abs(1.0 + cos_angle) > eps:
        v_to = cos_angle * v + sin_axis.cross(v) + (sin_axis.dot(v) / (1.0 + cos_angle)) * sin_axis
    return v_to


@qd.func
def func_signed_angle(axis: qd.types.vector(3), v_from: qd.types.vector(3), v_to: qd.types.vector(3)) -> float:
    """Return the angle about the unit 'axis' from 'v_from' to 'v_to', both unit and perpendicular to it."""
    sin_angle = qd.math.clamp(v_from.cross(v_to).dot(axis), -1.0, 1.0)
    cos_angle = qd.math.clamp(v_from.dot(v_to), -1.0, 1.0)
    return qd.atan2(sin_angle, cos_angle)


@qd.func
def func_clamp_edge_parameter(x: float):
    """Return a parameter along a segment clamped to [0, 1], and whether it is held at an end of the segment.

    A parameter held at an end has a zero derivative. One exactly at 0 lies on the interior side and one exactly at 1
    is held, so that the closest points of the two edges of a rod meeting at a vertex (the end of one, the start of the
    next) take the derivative of the same side of the vertex.
    """
    is_below = x < 0.0
    is_held = is_below or x >= 1.0
    return qd.select(is_held, qd.select(is_below, 0.0, 1.0), x), is_held


@qd.func
def func_closest_points_of_edges(
    p_a1: qd.types.vector(3), p_a2: qd.types.vector(3), p_b1: qd.types.vector(3), p_b2: qd.types.vector(3), eps: float
):
    """Return the parameters along the segments (p_a1, p_a2) and (p_b1, p_b2) of their closest points, in [0, 1], with
    whether each is held at an end of its segment.

    The degeneracy thresholds are relative to the lengths of the segments, 'eps' being the relative precision of the
    simulation, so that short edges resolve their closest points at any precision. The parameter of a degenerate
    configuration (parallel segments, a second segment of zero length) counts as held.

    A parameter held at an end has a zero derivative. One exactly at 0 lies on its interior side and one exactly at 1 is
    held (see func_clamp_edge_parameter): where rods cross exactly at a vertex, as rods laid on a grid do, every pair of
    edges sharing the vertex takes the derivative of the same side of it.
    """
    e_a, e_b = p_a2 - p_a1, p_b2 - p_b1
    e_ab = p_b1 - p_a1
    len_sq_a, len_sq_b = e_a.dot(e_a), e_b.dot(e_b)
    cross_ab = e_a.dot(e_b)
    proj_a, proj_b = e_a.dot(e_ab), e_b.dot(e_ab)
    det = len_sq_a * len_sq_b - cross_ab * cross_ab

    len_sq_sum = len_sq_a + len_sq_b

    t, is_t_held = gs.qd_float(0.0), True
    # The squared sine of the angle between the segments compares to the precision, which tells parallel segments
    if det > eps * len_sq_a * len_sq_b:
        t, is_t_held = func_clamp_edge_parameter((proj_a * len_sq_b - proj_b * cross_ab) / det)
    u, is_u_held = gs.qd_float(0.0), True
    if len_sq_b > eps * len_sq_sum:
        u, is_u_held = func_clamp_edge_parameter((t * cross_ab - proj_b) / len_sq_b)
    # The closest point of the first segment moves once the one of the second is held at an end
    if is_u_held:
        if len_sq_a > eps * len_sq_sum:
            t, is_t_held = func_clamp_edge_parameter((u * cross_ab + proj_a) / len_sq_a)
    return t, u, is_t_held, is_u_held


@qd.func
def func_constraint_target(i_v: int, i_b: int, rod_state: RodState, links_state: LinksState) -> qd.types.vector(3):
    """Return the target position of a constrained vertex, placed by the pose of its link where it follows one.

    The target is computed from the pose of the link where it is used, so that the gradient flows from the link to the
    vertex.
    """
    target_pos = rod_state.verts.target_pos[i_v, i_b]
    i_l = rod_state.verts.link_idx[i_v, i_b]
    if i_l >= 0:
        target_pos = qd_transform_by_trans_quat(target_pos, links_state.pos[i_l, i_b], links_state.quat[i_l, i_b])
    return target_pos


@qd.func
def func_compute_rod_forces(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Compute the geometry of the rods and the gradients of their elastic energies, from their current state.

    The material frames, the curvatures and the twists follow the discrete elastic rod model. Each edge and each hinge
    writes its own gradients, which the vertices and the edges gather afterward (see 'kernel_update_rod_velocities').

    The bending of a hinge is measured in the material frame of each of its two edges, each side carrying half of the
    energy with its own rest curvature: 'kappa_j = (kb . d2_j, -kb . d1_j)' and 'E = B / (4 l) sum_j |kappa_j -
    kappa_rest_j|^2', 'kb' being the curvature binormal, 'B' the bending modulus and 'l' the rest length of the hinge.
    The binormal is normal to both tangents, so each curvature has the length of the binormal whatever the twist: a
    round rod bends the same at any twist, which reaches the bending energy through the rest curvature alone. A
    curvature in a frame shared by the two edges would shrink as their frames turn apart, leaving a rod without twisting
    stiffness free to untwist its bending away.

    The binormal depends on each edge through its tangent, whose derivative with respect to the edge divides by the
    current length of the edge: the forces are the gradients of the energies whatever the stretch of the edges.

    Where the projections resolve the bending (see 'RodConfig.has_bending_projection'), the hinges take no bending
    force on their vertices nor bending torque on their edges, their energy and rest curvature being computed all the
    same.
    """
    for i_e, i_b in qd.ndrange(*rod_state.edges.theta.shape, axes=qd.static(eoa(rod_state.edges.theta))):
        i_v_s, i_v_e = rod_info.edges.verts_idx[i_e]
        i_r = rod_info.edges.rod_idx[i_e]
        edge = rod_state.verts.pos[i_v_e, i_b] - rod_state.verts.pos[i_v_s, i_b]
        length = edge.norm()
        tangent = edge / length
        theta = rod_state.edges.theta[i_e, i_b]
        d1_ref, d2_ref = rod_state.edges.d1_ref[i_e, i_b], rod_state.edges.d2_ref[i_e, i_b]
        rod_state.edges.length[i_e, i_b] = length
        rod_state.edges.tangent[i_e, i_b] = tangent
        rod_state.edges.d1[i_e, i_b] = qd.cos(theta) * d1_ref + qd.sin(theta) * d2_ref
        rod_state.edges.d2[i_e, i_b] = -qd.sin(theta) * d1_ref + qd.cos(theta) * d2_ref

        # Stretching, through the strain of the edge with respect to its rest length. The projections resolve the
        # stretching of an extensible rod (see func_gather_stretching), and the force acts on an inextensible one alone,
        # on the length its projections leave
        rest_length = rod_info.edges.rest_length[i_e]
        radius = 0.5 * (rod_info.verts.radius[i_v_s] + rod_info.verts.radius[i_v_e])
        stiffness_area = rod_state.rods.stretching_stiffness[i_r, i_b] * math.pi * radius * radius
        strain = length / rest_length - 1.0
        stretching_force = qd.Vector.zero(gs.qd_float, 3)
        if rod_info.rods.is_inextensible[i_r]:
            # The force integrates explicitly, stable while the highest frequency w of the lengths of the edges keeps
            # w dt < 2. The stiffnesses K pi r^2 / l of the two edges of each vertex bound w (Gershgorin): at most a
            # quarter of the lighter vertex mass over dt^2 each keeps w dt <= 1, as for the twist inertia (see
            # func_update_rod_velocities). The projections hold the length whatever the stiffness, so that a stiffer
            # value would only make the force blow up
            dt = rod_info.substep_dt[None]
            mass = qd.min(rod_info.verts.mass[i_v_s], rod_info.verts.mass[i_v_e])
            stiffness_area = qd.min(stiffness_area, 0.25 * mass * rest_length / (dt * dt))
            stretching_force = stiffness_area * strain * tangent
        rod_state.edges.stretching_energy[i_e, i_b] = 0.5 * stiffness_area * strain * strain * rest_length
        rod_state.edges.stretching_force[i_e, i_b] = stretching_force

    for i_h, i_b in qd.ndrange(*rod_state.hinges.twist.shape, axes=qd.static(eoa(rod_state.hinges.twist))):
        i_e_s, i_e_e = rod_info.hinges.edges_idx[i_h]
        i_v_m = rod_info.hinges.verts_idx[i_h][1]
        i_r = rod_info.verts.rod_idx[i_v_m]
        t_s, t_e = rod_state.edges.tangent[i_e_s, i_b], rod_state.edges.tangent[i_e_e, i_b]
        length_s, length_e = rod_state.edges.length[i_e_s, i_b], rod_state.edges.length[i_e_e, i_b]
        rest_length = rod_info.hinges.rest_length[i_h]
        radius = rod_info.verts.radius[i_v_m]
        area = math.pi * radius * radius

        chi = 1.0 + t_s.dot(t_e)
        kb = 2.0 * t_s.cross(t_e) / chi
        # The twist adds the rotation taking the reference director of the first edge, transported to the second, to
        # the reference director of the second
        d1_ref_transported = func_parallel_transport(t_s, t_e, rod_state.edges.d1_ref[i_e_s, i_b], rod_info.EPS[None])
        twist_ref = func_signed_angle(t_e, d1_ref_transported, rod_state.edges.d1_ref[i_e_e, i_b])
        twist = rod_state.edges.theta[i_e_e, i_b] - rod_state.edges.theta[i_e_s, i_b] + twist_ref
        rod_state.hinges.kb[i_h, i_b] = kb
        rod_state.hinges.twist[i_h, i_b] = twist

        # Twisting, through the twist of the hinge away from its rest twist, taken in [-pi, pi]. The reference twist is a
        # signed angle in (-pi, pi], and the holonomy of the transported reference frames drifts it across +-pi on a rod
        # kept moving, which would otherwise make the twist jump by 2 pi and load the hinge with a full turn. The wrap
        # by the arctangent of its sine and cosine has a unit derivative, so that the gradient stays that of the twist,
        # and applies past half a turn alone, which leaves every smaller twist exactly as it is.
        twist_offset = twist - rod_info.hinges.rest_twist[i_h]
        twist_wrapped = qd.atan2(qd.sin(twist_offset), qd.cos(twist_offset))
        twist_elastic = qd.select(qd.abs(twist_offset) > math.pi, twist_wrapped, twist_offset)
        twisting_modulus = rod_state.rods.twisting_stiffness[i_r, i_b] * area * radius * radius / 2.0
        twisting_scale = twisting_modulus * twist_elastic / rest_length
        twisting_energy = 0.5 * twisting_modulus * twist_elastic * twist_elastic / rest_length
        rod_state.hinges.twisting_energy[i_h, i_b] = twisting_energy
        twisting_dx_s = -twisting_scale * kb / (2.0 * length_s)
        twisting_dx_e = twisting_scale * kb / (2.0 * length_e)

        # Bending, each side carrying half of it, through the curvature in the material frame of its edge with respect
        # to the rest curvature of that side, which moves toward the curvature when their difference exceeds the plastic
        # yield. The binormal is normal to both tangents, so the transport of a frame with its tangent leaves the
        # curvature unchanged: the gradients with respect to the vertices go through the binormal alone, along the axis
        # gathering the differences of the two sides.
        bending_stiffness = rod_state.rods.bending_stiffness[i_r, i_b]
        bending_scale = bending_stiffness * area * radius * radius / (8.0 * rest_length)
        bending_energy = gs.qd_float(0.0)
        bending_axis = qd.Vector.zero(gs.qd_float, 3)
        bending_kappa_dot = gs.qd_float(0.0)
        for i_side in qd.static(range(2)):
            i_e = rod_info.hinges.edges_idx[i_h][i_side]
            d1, d2 = rod_state.edges.d1[i_e, i_b], rod_state.edges.d2[i_e, i_b]
            kappa = qd.Vector([kb.dot(d2), -kb.dot(d1)], dt=gs.qd_float)
            kappa_rest = rod_state.hinges.kappa_rest[i_h, i_side, i_b]
            if bending_stiffness > 0.0:
                kappa_elastic = kappa - kappa_rest
                kappa_elastic_sq = kappa_elastic.dot(kappa_elastic)
                # The yield is a curvature per unit length and the curvature of a hinge its integral over the rest
                # Voronoi length of the hinge
                plastic_yield = rod_info.rods.plastic_yield[i_r] * rest_length
                kappa_excess_sq = qd.max(0.0, kappa_elastic_sq - plastic_yield * plastic_yield)
                creep = rod_info.rods.plastic_creep[i_r] * kappa_excess_sq / (kappa_elastic_sq + rod_info.EPS[None])
                kappa_rest = kappa_rest + creep * kappa_elastic
            rod_state.hinges.kappa_rest_next[i_h, i_side, i_b] = kappa_rest
            kappa_diff = kappa - kappa_rest
            bending_energy = bending_energy + 0.5 * bending_scale * kappa_diff.dot(kappa_diff)
            bending_axis = bending_axis + kappa_diff[0] * d2 - kappa_diff[1] * d1
            bending_kappa_dot = bending_kappa_dot + kappa_diff.dot(kappa)
            # Turning the frame turns the curvature the other way, which changes the energy through a rest curvature
            bending_dtheta = bending_scale * (kappa_rest[1] * kappa[0] - kappa_rest[0] * kappa[1])
            if qd.static(rod_config.has_bending_projection):
                bending_dtheta = gs.qd_float(0.0)
            rod_state.hinges.edges_torque[i_h, i_side, i_b] = bending_dtheta + (2.0 * i_side - 1.0) * twisting_scale
        rod_state.hinges.bending_energy[i_h, i_b] = bending_energy
        bending_t_tilde = bending_kappa_dot * (t_s + t_e) / chi
        bending_de_s = bending_scale * (2.0 * t_e.cross(bending_axis) / chi - bending_t_tilde) / length_s
        bending_de_e = -bending_scale * (2.0 * t_s.cross(bending_axis) / chi + bending_t_tilde) / length_e
        if qd.static(rod_config.has_bending_projection):
            bending_de_s = qd.Vector.zero(gs.qd_float, 3)
            bending_de_e = qd.Vector.zero(gs.qd_float, 3)

        rod_state.hinges.verts_force[i_h, 0, i_b] = -bending_de_s + twisting_dx_s
        rod_state.hinges.verts_force[i_h, 1, i_b] = bending_de_s - bending_de_e - twisting_dx_s - twisting_dx_e
        rod_state.hinges.verts_force[i_h, 2, i_b] = bending_de_e + twisting_dx_e


@qd.kernel(fastcache=True)
def kernel_compute_rod_forces(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Compute the geometry of the rods and the gradients of their energies (see func_compute_rod_forces)."""
    func_compute_rod_forces(rod_state, rod_info, rod_config)


@qd.func
def func_update_rod_velocities(rod_state: RodState, rod_info: RodInfo):
    """Integrate the velocities and the twist rates of the rods over a substep, from the gradients of their energies.

    Every vertex and every edge gathers the gradients of the edges and hinges it belongs to, in a fixed order, which
    keeps the sums deterministic.
    """
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        if func_is_free(i_v, i_b, rod_state):
            energy_grad = qd.Vector.zero(gs.qd_float, 3)
            for i_slot in qd.static(range(2)):
                i_e = rod_info.verts.edges_idx[i_v][i_slot]
                if i_e >= 0:
                    # The vertex ends the first edge and starts the second
                    energy_grad += (1.0 - 2.0 * i_slot) * rod_state.edges.stretching_force[i_e, i_b]
            for i_slot in qd.static(range(3)):
                i_h = rod_info.verts.hinges_idx[i_v][i_slot]
                if i_h >= 0:
                    # The vertex is the last, middle and first vertex of the three hinges respectively
                    energy_grad += rod_state.hinges.verts_force[i_h, 2 - i_slot, i_b]
            dt = rod_info.substep_dt[None]
            vel = rod_state.verts.vel[i_v, i_b] - energy_grad / rod_info.verts.mass[i_v] * dt
            # Gravity is added after the damping, which would otherwise slow down the free fall
            rod_state.verts.vel[i_v, i_b] = vel * qd.exp(-dt * rod_info.damping[None]) + dt * rod_info.gravity[i_b]

    for i_e, i_b in qd.ndrange(*rod_state.edges.theta.shape, axes=qd.static(eoa(rod_state.edges.theta))):
        i_v_s, i_v_e = rod_info.edges.verts_idx[i_e]
        if func_is_free(i_v_s, i_b, rod_state) or func_is_free(i_v_e, i_b, rod_state):
            energy_grad = gs.qd_float(0.0)
            for i_slot in qd.static(range(2)):
                i_h = rod_info.edges.hinges_idx[i_e][i_slot]
                if i_h >= 0:
                    # The edge is the second and first edge of the two hinges respectively
                    energy_grad += rod_state.hinges.edges_torque[i_h, 1 - i_slot, i_b]
            dt = rod_info.substep_dt[None]
            twist_inertia = func_twist_inertia(i_e, i_b, rod_state, rod_info)
            omega = rod_state.edges.omega[i_e, i_b] - energy_grad / twist_inertia * dt
            rod_state.edges.omega[i_e, i_b] = omega * qd.exp(-dt * rod_info.angular_damping[None])


@qd.kernel(fastcache=True)
def kernel_update_rod_velocities(rod_state: RodState, rod_info: RodInfo):
    """Integrate the velocities and twist rates of the rods over a substep (see func_update_rod_velocities)."""
    func_update_rod_velocities(rod_state, rod_info)


@qd.func
def func_gather_stretching(
    i_v: int, i_b: int, inv_mass_scale: float, rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()
) -> qd.types.vector(3):
    """Return the sum of the corrections the stretching constraints of the edges of a vertex ask of its position, and
    write the step of the multiplier of the edge the vertex starts.

    Each edge is a compliant, damped constraint on its length (extended position-based dynamics, XPBD): the step of its
    multiplier is 'dlambda = -(C + a lambda + g n . dx) / ((1 + g) w + a)', with 'C' the stretch of the edge, 'lambda'
    its multiplier, 'w' the sum of the inverse masses of its two vertices, 'n' its tangent, 'dx' the move of its second
    vertex relative to its first one since the start of the substep, 'a = l / (K A dt^2)' its compliance over the
    squared substep and 'g = eta / (K dt)' its damping, 'K' and 'eta' being the stretching stiffness and damping of the
    rod, 'A' its cross-section and 'l' the rest length of the edge. An inextensible rod takes zero compliance and zero
    damping, which projects the edge onto its rest length. Each edge splits the correction between its two vertices in
    proportion to their inverse masses. `inv_mass_scale` multiplies 'w' in the denominator (see
    'first_stretching_inv_mass_scale' in RodInfo). Where the projections resolve some bending, the positions are those
    the corrections of the bending of every color leave, the stretching being projected after it (see
    func_project_rod_bending).
    """
    dp = qd.Vector.zero(gs.qd_float, 3)
    for i_slot in qd.static(range(2)):
        i_e = rod_info.verts.edges_idx[i_v][i_slot]
        if i_e >= 0:
            multiplier_delta = gs.qd_float(0.0)
            i_r = rod_info.edges.rod_idx[i_e]
            i_v_s, i_v_e = rod_info.edges.verts_idx[i_e]
            inv_mass_s = func_inverse_mass(i_v_s, i_b, rod_state, rod_info)
            inv_mass_e = func_inverse_mass(i_v_e, i_b, rod_state, rod_info)
            inv_mass_sum = inv_mass_scale * (inv_mass_s + inv_mass_e)
            pos_s = func_bending_corrected_position(i_v_s, i_b, rod_state, rod_config)
            pos_e = func_bending_corrected_position(i_v_e, i_b, rod_state, rod_config)
            edge = pos_e - pos_s
            length = edge.norm()
            if inv_mass_sum > rod_info.EPS[None] and length > rod_info.EPS[None]:
                # The step is computed with its numerator and denominator multiplied by the stiffness, which keeps it
                # finite and smooth down to zero stiffness, where the edge stretches freely. An inextensible rod takes
                # a unit factor and no compliance nor damping, whose zero terms leave its correction to the rounding
                # of the bare projection.
                stiffness = gs.qd_float(1.0)
                compliance_stiffness = gs.qd_float(0.0)
                damping_stiffness = gs.qd_float(0.0)
                if not rod_info.rods.is_inextensible[i_r]:
                    dt = rod_info.substep_dt[None]
                    radius = 0.5 * (rod_info.verts.radius[i_v_s] + rod_info.verts.radius[i_v_e])
                    stiffness = rod_state.rods.stretching_stiffness[i_r, i_b]
                    compliance_stiffness = rod_info.edges.rest_length[i_e] / (math.pi * radius * radius * dt * dt)
                    damping_stiffness = rod_state.rods.stretching_damping[i_r, i_b] / dt
                # The displacements of the vertices since the start of the substep, to which the bending, where the
                # projections resolve it, adds the corrections it has not applied yet
                dp_substep_s = rod_state.verts.dp_substep[i_v_s, i_b]
                dp_substep_e = rod_state.verts.dp_substep[i_v_e, i_b]
                if qd.static(rod_config.has_bending_projection):
                    dp_substep_s = dp_substep_s + func_bending_correction(i_v_s, i_b, rod_state)
                    dp_substep_e = dp_substep_e + func_bending_correction(i_v_e, i_b, rod_state)
                move = dp_substep_e - dp_substep_s
                residual = (
                    stiffness * (length - rod_info.edges.rest_length[i_e])
                    + compliance_stiffness * rod_state.edges.stretching_multiplier[i_e, i_b]
                    + damping_stiffness * move.dot(edge) / length
                )
                denominator = (stiffness + damping_stiffness) * inv_mass_sum + compliance_stiffness
                correction = residual / (denominator * length) * edge
                multiplier_delta = -residual / denominator
                # The vertex ends the first edge and starts the second
                if qd.static(i_slot == 0):
                    dp -= inv_mass_e * correction
                else:
                    dp += inv_mass_s * correction
            # Each edge has one first vertex, the only one to write its step
            if qd.static(i_slot == 1):
                rod_state.edges.stretching_multiplier_delta[i_e, i_b] = multiplier_delta
    return dp


@qd.func
def func_bending_color(i_h: int, rod_info: RodInfo) -> int:
    """Return the color of a hinge in the projection of the bending, which no hinge sharing a vertex with it takes.

    A hinge takes its index modulo 3, except in a loop of 3 n + 1 hinges, whose last hinge takes the color 3, in a loop
    of 3 n + 2 hinges but 5, whose second and second to last hinges take the color 3, and in a loop of 5 hinges, whose
    last two take the colors 3 and 4 (see 'n_bending_colors' in RodConfig).
    """
    # The hinges of a rod are numbered consecutively along it, and two hinges share a vertex when at most two apart: the
    # index modulo 3 colors an open rod, and a loop of a multiple of 3 hinges across its closure. Any other loop closes
    # on hinges two apart of the same color, which the colors above separate, three apart in a loop of 3 n + 2 hinges.
    # The five hinges of a loop of 5 all share vertices
    i_v_s, i_v_m, i_v_e = rod_info.hinges.verts_idx[i_h]
    i_r = rod_info.verts.rod_idx[i_v_m]
    color = i_h % 3
    if rod_info.rods.is_loop[i_r]:
        n_hinges = rod_info.rods.n_edges[i_r]
        if n_hinges % 3 != 0:
            # The loop closes between the last vertex and the first: the hinge centered two vertices further along,
            # or two vertices back, precedes it, or follows it, only across that closure
            is_last = i_v_e < i_v_m
            is_second_to_last = not is_last and rod_info.verts.hinges_idx[i_v_e][2] < i_h
            if n_hinges == 5:
                if is_last:
                    color = 3
                elif is_second_to_last:
                    color = 4
            elif n_hinges % 3 == 1:
                if is_last:
                    color = 3
            else:
                is_second = i_v_s < i_v_m and rod_info.verts.hinges_idx[i_v_s][0] > i_h
                if is_second or is_second_to_last:
                    color = 3
    return color


@qd.func
def func_bending_corrected_position(
    i_v: int, i_b: int, rod_state: RodState, rod_config: qd.template()
) -> qd.types.vector(3):
    """Return the position of a vertex corrected by the bending of every hinge, from which the stretching starts (see
    func_project_rod_bending)."""
    pos = rod_state.verts.pos[i_v, i_b]
    if qd.static(rod_config.has_bending_projection):
        # The vertex is the last, middle and first vertex of its three hinges respectively
        for i_slot in qd.static(range(3)):
            pos = pos + rod_state.verts.dp_bending[i_v, i_slot, i_b]
    return pos


@qd.func
def func_bending_correction(i_v: int, i_b: int, rod_state: RodState) -> qd.types.vector(3):
    """Return the correction of the position of a vertex by the bending of every hinge, where the projections resolve
    the bending (see func_project_rod_bending)."""
    dp = rod_state.verts.dp_bending[i_v, 0, i_b]
    # The vertex is the last, middle and first vertex of its three hinges respectively
    for i_slot in qd.static(range(1, 3)):
        dp = dp + rod_state.verts.dp_bending[i_v, i_slot, i_b]
    return dp


@qd.func
def func_bending_position(
    i_v: int, i_b: int, is_before_a: bool, is_before_b: bool, rod_state: RodState, i_slot_own: qd.template()
) -> qd.types.vector(3):
    """Return the position of a vertex that the projection of the bending of a hinge starts from.

    The vertex takes the slot `i_slot_own` in the hinge being projected, whose correction it leaves out, and is
    corrected by its two other hinges, in the order of their slots, where they have a color before the one of that hinge
    (`is_before_a` and `is_before_b`).
    """
    pos = rod_state.verts.pos[i_v, i_b]
    # The vertex is the last, middle and first vertex of its three hinges respectively
    for i_slot in qd.static(range(3)):
        if qd.static(i_slot != i_slot_own):
            is_before = is_before_a
            # The second of the two other slots: the last slot, or the middle one for the first vertex of the hinge
            if qd.static(i_slot == (1 if i_slot_own == 2 else 2)):
                is_before = is_before_b
            if is_before:
                pos = pos + rod_state.verts.dp_bending[i_v, i_slot, i_b]
    return pos


@qd.func
def func_bending_twist_step(i_e: int, i_b: int, rod_state: RodState, rod_info: RodInfo) -> float:
    """Return the change of the twist angle of an edge that the bending of its hinges asked in the last projection."""
    dtheta = gs.qd_float(0.0)
    for i_slot in qd.static(range(2)):
        i_h = rod_info.edges.hinges_idx[i_e][i_slot]
        if i_h >= 0:
            # The edge is the second and first edge of the two hinges respectively
            dtheta = dtheta + rod_state.hinges.bending_multipliers[i_h, 4, i_b][1 - i_slot]
    return dtheta


@qd.func
def func_twist_inertia(i_e: int, i_b: int, rod_state: RodState, rod_info: RodInfo) -> float:
    """Return the rotational inertia of an edge about its tangent, raised where the substep is too long to integrate
    its twist stably.

    The explicit step of the twist is stable for a highest twist frequency w with w dt < 2, which the sum of the
    twisting stiffnesses of the hinges of each edge bounds (Gershgorin): an inertia of at least 2 dt^2 times that sum
    keeps w dt <= 1, the twist then following its energy within a few substeps.
    """
    i_r = rod_info.edges.rod_idx[i_e]
    dt = rod_info.substep_dt[None]
    twisting_stiffness_sum = rod_state.rods.twisting_stiffness[i_r, i_b] * rod_info.edges.hinges_polar_moment[i_e]
    return qd.max(rod_info.edges.twist_inertia[i_e], 2.0 * dt * dt * twisting_stiffness_sum)


@qd.func
def func_solve_spd(matrix: qd.types.matrix(4, 4), rhs: qd.types.vector(4)) -> qd.types.vector(4):
    """Return the solution of a linear system of symmetric positive definite matrix, by its LDL^T factorization."""
    # The factorization unrolls into a few products per entry, where the inverse of the matrix expands its cofactors,
    # which compiles much longer with gradients
    n = qd.static(rhs.n)
    lower = qd.Matrix.identity(gs.qd_float, n)
    diag = qd.Vector.zero(gs.qd_float, n)
    for i_j in qd.static(range(n)):
        value = matrix[i_j, i_j]
        for i_k in qd.static(range(i_j)):
            value = value - lower[i_j, i_k] * lower[i_j, i_k] * diag[i_k]
        diag[i_j] = value
        for i_i in qd.static(range(i_j + 1, n)):
            value = matrix[i_i, i_j]
            for i_k in qd.static(range(i_j)):
                value = value - lower[i_i, i_k] * lower[i_j, i_k] * diag[i_k]
            lower[i_i, i_j] = value / diag[i_j]
    solution = qd.Vector.zero(gs.qd_float, n)
    for i_i in qd.static(range(n)):
        value = rhs[i_i]
        for i_k in qd.static(range(i_i)):
            value = value - lower[i_i, i_k] * solution[i_k]
        solution[i_i] = value
    for i_i in qd.static(range(n)):
        solution[i_i] = solution[i_i] / diag[i_i]
    for i_r in qd.static(range(n)):
        i_i = qd.static(n - 1 - i_r)
        value = solution[i_i]
        for i_k in qd.static(range(i_i + 1, n)):
            value = value - lower[i_k, i_i] * solution[i_k]
        solution[i_i] = value
    return solution


@qd.func
def func_project_hinge_bending(i_h: int, i_b: int, i_color: int, rod_state: RodState, rod_info: RodInfo):
    """Compute the step of the multipliers of the bending constraints of a hinge, and the corrections it asks of its
    vertices and edges (see func_project_rod_bending).

    The hinge, of color `i_color`, starts from the positions and twist angles the hinges of the colors before it leave.
    """
    i_v_s, i_v_m, i_v_e = rod_info.hinges.verts_idx[i_h]
    # The hinges sharing a vertex with this one, centered two and one vertices back and one and two vertices further
    # along, whether each has a color before this one, the hinges an open rod lacks correcting nothing
    is_before = qd.Vector.zero(gs.qd_int, 4)
    for i_k in qd.static(range(4)):
        i_h_k = rod_info.verts.hinges_idx[(i_v_s, i_v_m, i_v_m, i_v_e)[i_k]][(0, 0, 2, 2)[i_k]]
        if i_h_k >= 0:
            if func_bending_color(i_h_k, rod_info) < i_color:
                is_before[i_k] = 1
    # The first, middle and last vertex of the hinge take it as their third, second and first hinge, the two hinges
    # before it as their first and second, the two after it as their second and third
    pos_m = func_bending_position(i_v_m, i_b, is_before[1] == 1, is_before[2] == 1, rod_state, 1)
    edge_s = pos_m - func_bending_position(i_v_s, i_b, is_before[0] == 1, is_before[1] == 1, rod_state, 2)
    edge_e = func_bending_position(i_v_e, i_b, is_before[2] == 1, is_before[3] == 1, rod_state, 0) - pos_m
    length_s, length_e = edge_s.norm(), edge_e.norm()
    # The curvature binormal kb = 2 e_s x e_e / D, with D = |e_s| |e_e| + e_s . e_e, and its derivatives with respect
    # to the first edge, -(2 [e_e]x + kb (|e_e| t_s + e_e)^T) / D, and to the second, (2 [e_s]x - kb (|e_s| t_e +
    # e_s)^T) / D
    denominator = length_s * length_e + edge_s.dot(edge_e)
    kb = 2.0 * edge_s.cross(edge_e) / denominator
    jac_edge_s = (
        -(2.0 * gu.qd_vec_to_skew(edge_e) + kb.outer_product(length_e / length_s * edge_s + edge_e)) / denominator
    )
    jac_edge_e = (
        2.0 * gu.qd_vec_to_skew(edge_s) - kb.outer_product(length_s / length_e * edge_e + edge_s)
    ) / denominator
    inv_mass_s = func_inverse_mass(i_v_s, i_b, rod_state, rod_info)
    inv_mass_m = func_inverse_mass(i_v_m, i_b, rod_state, rod_info)
    inv_mass_e = func_inverse_mass(i_v_e, i_b, rod_state, rod_info)
    jac_s, jac_m, jac_e = -jac_edge_s, jac_edge_s - jac_edge_e, jac_edge_e
    schur_kb = (
        inv_mass_s * (jac_s @ jac_s.transpose())
        + inv_mass_m * (jac_m @ jac_m.transpose())
        + inv_mass_e * (jac_e @ jac_e.transpose())
    )

    # The material frames of the two edges at these positions: their frames at the start of the substep, turned by the
    # twist angles the projections reached, and carried onto the tangents by parallel transport. The curvature of each
    # side is the binormal in the frame of its edge, (kb . d2, -kb . d1), whose rows of derivative are taken as d2 and
    # -d1 times the derivative of the binormal. They leave out the turn of the frame the transport adds as the tangent
    # moves (the change of the reference twist), which vanishes only at the tangent of the start of the substep: the
    # step is a Gauss-Newton step on that approximate derivative, the constraint itself being evaluated exactly
    rows = qd.Matrix.zero(gs.qd_float, 4, 3)
    curvature = qd.Vector.zero(gs.qd_float, 4)
    constraint = qd.Vector.zero(gs.qd_float, 4)
    schur = qd.Matrix.zero(gs.qd_float, 4, 4)
    inv_inertia = qd.Vector.zero(gs.qd_float, 2)
    for i_side in qd.static(range(2)):
        i_e = rod_info.hinges.edges_idx[i_h][i_side]
        edge = edge_s
        length = length_s
        if qd.static(i_side == 1):
            edge = edge_e
            length = length_e
        # The edge turned by the step of its other hinge where that hinge has a color before this one: the edge is the
        # first edge of this hinge and the second of the one before it, or the reverse
        theta = rod_state.edges.theta[i_e, i_b]
        if is_before[1 + i_side] == 1:
            i_h_other = rod_info.edges.hinges_idx[i_e][i_side]
            theta = theta + rod_state.hinges.bending_multipliers[i_h_other, 4, i_b][1 - i_side]
        d1_ref, d2_ref = rod_state.edges.d1_ref[i_e, i_b], rod_state.edges.d2_ref[i_e, i_b]
        tangent = edge / length
        d1 = func_parallel_transport(
            rod_state.edges.tangent[i_e, i_b],
            tangent,
            qd.cos(theta) * d1_ref + qd.sin(theta) * d2_ref,
            rod_info.EPS[None],
        )
        d2 = tangent.cross(d1)
        kappa = qd.Vector([kb.dot(d2), -kb.dot(d1)], dt=gs.qd_float)
        kappa_rest = rod_state.hinges.kappa_rest_next[i_h, i_side, i_b]
        for i_k in qd.static(range(3)):
            rows[2 * i_side, i_k] = d2[i_k]
            rows[2 * i_side + 1, i_k] = -d1[i_k]
        for i_k in qd.static(range(2)):
            curvature[2 * i_side + i_k] = kappa[i_k]
            constraint[2 * i_side + i_k] = kappa[i_k] - kappa_rest[i_k]
        # Turning the frame by an angle turns the curvature the other way, at the rate (kappa_1, -kappa_0). The edge
        # turns at the inertia of its explicit twist, which keeps its twisting energy and its bending one in balance
        i_v_a, i_v_b = rod_info.edges.verts_idx[i_e]
        if func_is_free(i_v_a, i_b, rod_state) or func_is_free(i_v_b, i_b, rod_state):
            inv_inertia[i_side] = 1.0 / func_twist_inertia(i_e, i_b, rod_state, rod_info)
        for i_k in qd.static(range(2)):
            for i_l in qd.static(range(2)):
                schur[2 * i_side + i_k, 2 * i_side + i_l] = (
                    inv_inertia[i_side] * (1.0 - 2.0 * i_k) * (1.0 - 2.0 * i_l) * kappa[1 - i_k] * kappa[1 - i_l]
                )
    schur = schur + rows @ schur_kb @ rows.transpose()

    i_r = rod_info.verts.rod_idx[i_v_m]
    radius = rod_info.verts.radius[i_v_m]
    dt = rod_info.substep_dt[None]
    stiffness_dt_sq = (
        rod_state.rods.bending_stiffness[i_r, i_b] * math.pi * radius**4 / (8.0 * rod_info.hinges.rest_length[i_h])
    ) * (dt * dt)
    multipliers = qd.Vector(
        [
            rod_state.hinges.bending_multipliers[i_h, 0, i_b][0],
            rod_state.hinges.bending_multipliers[i_h, 0, i_b][1],
            rod_state.hinges.bending_multipliers[i_h, 1, i_b][0],
            rod_state.hinges.bending_multipliers[i_h, 1, i_b][1],
        ],
        dt=gs.qd_float,
    )
    system = stiffness_dt_sq * schur + qd.Matrix.identity(gs.qd_float, 4)
    step = -func_solve_spd(system, stiffness_dt_sq * constraint + multipliers)
    rod_state.hinges.bending_multipliers[i_h, 2, i_b] = qd.Vector([step[0], step[1]], dt=gs.qd_float)
    rod_state.hinges.bending_multipliers[i_h, 3, i_b] = qd.Vector([step[2], step[3]], dt=gs.qd_float)
    rod_state.hinges.bending_multipliers[i_h, 4, i_b] = qd.Vector(
        [
            inv_inertia[0] * (curvature[1] * step[0] - curvature[0] * step[1]),
            inv_inertia[1] * (curvature[3] * step[2] - curvature[2] * step[3]),
        ],
        dt=gs.qd_float,
    )
    # Each vertex moves by its inverse mass times the derivative of the curvatures with respect to it, transposed,
    # applied to the step. The vertex is the first, middle and last vertex of the hinge, and the hinge the third, second
    # and first of its hinges
    kb_step = rows.transpose() @ step
    rod_state.verts.dp_bending[i_v_s, 2, i_b] = inv_mass_s * (jac_s.transpose() @ kb_step)
    rod_state.verts.dp_bending[i_v_m, 1, i_b] = inv_mass_m * (jac_m.transpose() @ kb_step)
    rod_state.verts.dp_bending[i_v_e, 0, i_b] = inv_mass_e * (jac_e.transpose() @ kb_step)


@qd.func
def func_apply_bending_twist_step(i_e: int, i_b: int, rod_state: RodState, rod_info: RodInfo):
    """Turn an edge by the change of its twist angle that the bending of its hinges asked in the last projection.

    Its twist rate changes with it, so that the edge keeps the move, as the velocities of the vertices do.
    """
    dtheta = func_bending_twist_step(i_e, i_b, rod_state, rod_info)
    rod_state.edges.theta[i_e, i_b] = rod_state.edges.theta[i_e, i_b] + dtheta
    rod_state.edges.omega[i_e, i_b] = rod_state.edges.omega[i_e, i_b] + dtheta / rod_info.substep_dt[None]


@qd.func
def func_project_rod_bending(i_color: qd.template(), rod_state: RodState, rod_info: RodInfo):
    """Compute the corrections of the bending constraints of the hinges of a color, and the steps of their multipliers.

    Each color starts from the positions and twist angles the colors before it leave, and the stretching is projected
    after them all (see func_gather_rod_bending_stretching).

    Each side of a hinge is a compliant constraint on its curvature in the material frame of its edge, against its
    rest curvature (extended position-based dynamics, XPBD): C = kappa - kappa_rest, of stiffness k = E pi r^4 / (8
    l), so that k |C|^2 / 2 over both sides is the bending energy of the hinge (see func_compute_rod_forces). The
    curvatures depend on the positions of the three vertices of the hinge through its binormal, and on the twist
    angles of its two edges through their frames, which keeps the constraint unchanged by a rotation of the hinge: a
    rod spinning with a rest curvature turns its edges with it. The step of the four multipliers solves (I + k dt^2
    S) dlambda = -(k dt^2 C + lambda), S being the sum over the vertices and the edges of their inverse mass or
    inertia times J J^T, J the derivative of C with respect to their position or angle, each of which moves by its
    inverse mass or inertia times J^T dlambda, each hinge writing the corrections of its own vertices.
    """
    # Two hinges of a color share no vertex, so that each color is an exact block Gauss-Seidel step, converging without
    # relaxation. The colors run one kernel launch each, the color an argument of the kernel passed by reference (see
    # func_project_rod_contacts), so that the projection of a hinge compiles once
    for i_h, i_b in qd.ndrange(*rod_state.hinges.twist.shape, axes=qd.static(eoa(rod_state.hinges.twist))):
        if func_bending_color(i_h, rod_info) == i_color:
            func_project_hinge_bending(i_h, i_b, i_color, rod_state, rod_info)


@qd.kernel(fastcache=True)
def kernel_project_rod_bending(i_color: int, rod_state: RodState, rod_info: RodInfo):
    """Run the projection of the bending of the hinges of a color (see func_project_rod_bending)."""
    func_project_rod_bending(i_color, rod_state, rod_info)


@qd.kernel(graph=True, fastcache=True)
def kernel_project_rod_substep_bending(i_color: int, rod_state: RodState, rod_info: RodInfo):
    """Run the projection of the bending of the hinges of a color, as one graph (see func_project_rod_bending)."""
    func_project_rod_bending(i_color, rod_state, rod_info)


@qd.func
def func_gather_rod_bending_stretching(
    i_iter: qd.template(), rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()
):
    """Compute the corrections of the stretching constraints from the positions the bending of every hinge leaves, where
    the projections resolve the bending.

    `i_iter` is the index of the projection in the substep, the argument of the kernel passed by reference (see
    func_project_rod_contacts), the first projection taking the inverse masses scaled for it (see RodInfo and
    'kernel_project_rod_stretching').
    """
    # The stretching projected after the bending keeps the rods at their length when the projections end
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        inv_mass_scale = gs.qd_float(1.0)
        if i_iter == 0:
            inv_mass_scale = rod_info.first_stretching_inv_mass_scale[None]
        rod_state.verts.dp_stretching[i_v, i_b] = func_gather_stretching(
            i_v, i_b, inv_mass_scale, rod_state, rod_info, rod_config
        )


@qd.kernel(fastcache=True)
def kernel_gather_rod_bending_stretching(
    i_iter: int, rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()
):
    """Compute the corrections of the stretching constraints after the bending (see
    func_gather_rod_bending_stretching)."""
    func_gather_rod_bending_stretching(i_iter, rod_state, rod_info, rod_config)


@qd.func
def func_integrate_rod_positions(
    rod_state: RodState, links_state: LinksState, rod_info: RodInfo, rod_config: qd.template()
):
    """Integrate the positions and the twist angles of the rods over a substep, the constrained vertices placed at their
    targets, then compute the first corrections of their stretching constraints.

    The corrections start from multipliers at zero, the stretching taking the inverse masses scaled for its first
    projection (see RodInfo and 'kernel_project_rod_stretching'). Where the projections resolve some bending, the
    multipliers of the bending start at zero and the corrections of both constraints are left to the kernels of the
    bending and of the stretching after it (see func_project_rod_bending).
    """
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        rod_state.verts.pos_prev[i_v, i_b] = rod_state.verts.pos[i_v, i_b]
        # See 'is_constrained' in RodVertsState. The vertex stays there to the end of the substep, every correction
        # being scaled by its zero inverse mass, and its displacement is the one to its target, from which the end of
        # the substep places it again (see func_finalize_rod_positions).
        dp = qd.Vector.zero(gs.qd_float, 3)
        if rod_state.verts.is_constrained[i_v, i_b]:
            dp = func_constraint_target(i_v, i_b, rod_state, links_state) - rod_state.verts.pos[i_v, i_b]
        elif func_is_free(i_v, i_b, rod_state):
            dp = rod_info.substep_dt[None] * rod_state.verts.vel[i_v, i_b]
        rod_state.verts.pos[i_v, i_b] = rod_state.verts.pos[i_v, i_b] + dp
        rod_state.verts.dp_substep[i_v, i_b] = dp

    for i_e, i_b in qd.ndrange(*rod_state.edges.theta.shape, axes=qd.static(eoa(rod_state.edges.theta))):
        i_v_s, i_v_e = rod_info.edges.verts_idx[i_e]
        if func_is_free(i_v_s, i_b, rod_state) or func_is_free(i_v_e, i_b, rod_state):
            rod_state.edges.theta[i_e, i_b] = (
                rod_state.edges.theta[i_e, i_b] + rod_info.substep_dt[None] * rod_state.edges.omega[i_e, i_b]
            )
        rod_state.edges.stretching_multiplier[i_e, i_b] = 0.0

    if qd.static(rod_config.has_bending_projection):
        for i_h, i_b in qd.ndrange(*rod_state.hinges.twist.shape, axes=qd.static(eoa(rod_state.hinges.twist))):
            for i_side in qd.static(range(2)):
                rod_state.hinges.bending_multipliers[i_h, i_side, i_b] = qd.Vector.zero(gs.qd_float, 2)
        # The slots of the hinges a vertex at the end of an open rod lacks correct nothing, every other one being
        # written by its hinge
        for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
            for i_slot in qd.static(range(3)):
                if rod_info.verts.hinges_idx[i_v][i_slot] < 0:
                    rod_state.verts.dp_bending[i_v, i_slot, i_b] = qd.Vector.zero(gs.qd_float, 3)
    else:
        for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
            rod_state.verts.dp_stretching[i_v, i_b] = func_gather_stretching(
                i_v, i_b, rod_info.first_stretching_inv_mass_scale[None], rod_state, rod_info, rod_config
            )


@qd.kernel(fastcache=True)
def kernel_integrate_rod_positions(
    rod_state: RodState, links_state: LinksState, rod_info: RodInfo, rod_config: qd.template()
):
    """Integrate the positions and twist angles of the rods over a substep (see func_integrate_rod_positions)."""
    func_integrate_rod_positions(rod_state, links_state, rod_info, rod_config)


# The projections of the stretching and contact constraints run as a chain of kernels, each applying the corrections the
# previous one computed before computing its own from the positions this leaves. Within a kernel, the positions, their
# displacement over the substep ('dp_substep') and the multipliers of the stretching are written once, linearly, before
# any loop reads them, so that autodiff reverses every loop at the values it read. The chain of a substep is:
# 'kernel_integrate_rod_positions', then for each projection the contacts and the stretching of the next one, then the
# friction of the rod-rod contacts ('kernel_project_rod_friction'), the contacts with the rigid geoms where the rods
# couple with them ('LegacyCoupler.project_rod_rigid_contacts'), and 'kernel_finalize_rod_positions'. Where the
# projections resolve some bending, the integration and each stretching but the last are followed by the bending of each
# color and the corrections of the stretching after it ('RodSolver._project_bending'), which the graph of a projection
# computes in its first loop ('kernel_project_rod_iteration').
@qd.func
def func_project_rod_stretching(
    rod_state: RodState, rod_info: RodInfo, rod_config: qd.template(), project_stretching: qd.template()
):
    """
    Apply the corrections of the last projection, then compute the corrections of the stretching constraints.

    Where `project_stretching` (a literal, or the argument of the kernel passed by reference, see
    func_project_rod_contacts) is false, nothing is done: the last projection of a substep leaves the corrections of its
    contacts to the next stage.
    """
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        if project_stretching:
            dp = func_last_projection_correction(i_v, i_b, rod_state, rod_config)
            rod_state.verts.pos[i_v, i_b] = rod_state.verts.pos[i_v, i_b] + dp
            rod_state.verts.dp_substep[i_v, i_b] = rod_state.verts.dp_substep[i_v, i_b] + dp
    func_gather_rod_stretching(rod_state, rod_info, rod_config, project_stretching)


@qd.func
def func_gather_rod_stretching(
    rod_state: RodState, rod_info: RodInfo, rod_config: qd.template(), project_stretching: qd.template()
):
    """Add the steps of the multipliers of the last projection, then compute the corrections of the stretching
    constraints, on request (see func_project_rod_stretching).

    Where the projections resolve some bending, the edges also turn by the twist the bending asked, and the corrections
    are left to the bending and the stretching after it (see func_gather_rod_bending_stretching).
    """
    for i_e, i_b in qd.ndrange(*rod_state.edges.theta.shape, axes=qd.static(eoa(rod_state.edges.theta))):
        if project_stretching:
            rod_state.edges.stretching_multiplier[i_e, i_b] = (
                rod_state.edges.stretching_multiplier[i_e, i_b] + rod_state.edges.stretching_multiplier_delta[i_e, i_b]
            )
            if qd.static(rod_config.has_bending_projection):
                func_apply_bending_twist_step(i_e, i_b, rod_state, rod_info)
    if qd.static(rod_config.has_bending_projection):
        for i_h, i_b in qd.ndrange(*rod_state.hinges.twist.shape, axes=qd.static(eoa(rod_state.hinges.twist))):
            if project_stretching:
                for i_side in qd.static(range(2)):
                    rod_state.hinges.bending_multipliers[i_h, i_side, i_b] = (
                        rod_state.hinges.bending_multipliers[i_h, i_side, i_b]
                        + rod_state.hinges.bending_multipliers[i_h, 2 + i_side, i_b]
                    )
    else:
        for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
            if project_stretching:
                rod_state.verts.dp_stretching[i_v, i_b] = func_gather_stretching(
                    i_v, i_b, inv_mass_scale=1.0, rod_state=rod_state, rod_info=rod_info, rod_config=rod_config
                )


@reversed_with_atomic_sums
@qd.kernel(fastcache=True)
def kernel_project_rod_stretching(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Run a projection of the stretching constraints (see func_project_rod_stretching)."""
    func_project_rod_stretching(rod_state, rod_info, rod_config, project_stretching=True)


# FIXME: quadrants#1001 - the backward pass saves what a kernel may write by its source, both branches of a static
# condition counted, so that the projection without carry-free sums is a kernel of its own, free of their read-back.
# The kernel spares copies under upstream's recorder alone, which saves every array an earlier entry used: the local
# rule of saving the arrays read since their last write (see LaunchRecorder) restores 'dp_contact' once per projection
# either way, since the projection reads it.
@reversed_with_atomic_sums
@qd.kernel(fastcache=True)
def kernel_project_rod_stretching_atomic(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Run a projection of the stretching constraints whose contacts sum through atomics, without
    `is_deterministic` (see func_project_rod_stretching)."""
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        dp = func_taken_projection_correction(i_v, i_b, rod_state, rod_config)
        rod_state.verts.pos[i_v, i_b] = rod_state.verts.pos[i_v, i_b] + dp
        rod_state.verts.dp_substep[i_v, i_b] = rod_state.verts.dp_substep[i_v, i_b] + dp
    func_gather_rod_stretching(rod_state, rod_info, rod_config, project_stretching=True)


@qd.func
def func_is_rod_edge_pair_valid(i_e_a: int, i_e_b: int, rod_info: RodInfo) -> bool:
    """Return whether two edges, the first of a smaller index than the second, are close enough to collide at all.

    Two edges of the same rod closer along it than the adjacent gap do not collide, the gap of a loop counting the
    shortest way around it.
    """
    i_r_a, i_r_b = rod_info.edges.rod_idx[i_e_a], rod_info.edges.rod_idx[i_e_b]
    is_valid = i_r_a != i_r_b
    if not is_valid:
        gap = i_e_b - i_e_a
        if rod_info.rods.is_loop[i_r_a]:
            gap = qd.min(gap, rod_info.rods.n_edges[i_r_a] - gap)
        is_valid = gap > rod_info.adjacent_gap[None]
    return is_valid


@qd.func
def func_is_rod_broadphase_overlap(i_e_a: int, i_e_b: int, i_b: int, rod_state: RodState, rod_info: RodInfo) -> bool:
    """Return whether the leaf boxes of two edges in the broadphase hierarchy overlapped when the broadphase ran."""
    i_n_a, i_n_b = rod_info.n_bvh_leaves[None] + i_e_a, rod_info.n_bvh_leaves[None] + i_e_b
    return (rod_state.broadphase.nodes_max[i_n_a, i_b] - rod_state.broadphase.nodes_min[i_n_b, i_b]).min() >= 0.0 and (
        rod_state.broadphase.nodes_max[i_n_b, i_b] - rod_state.broadphase.nodes_min[i_n_a, i_b]
    ).min() >= 0.0


@qd.func
def func_query_rod_bvh(
    i_e: int, i_b: int, i_start: int, rod_state: RodState, rod_info: RodInfo, is_filling: qd.template()
):
    """Walk the hierarchy of the broadphase for an edge and find the pairs it starts, the edges of a larger index that
    overlap it and may collide with it, in increasing order of index.

    The edges walk the implicit tree depth first through the heap indices alone, without a stack: the next node after a
    node that is skipped or a leaf follows from its index. 'is_filling' selects the pass: the first counts the pairs of
    the edge, the second writes them to its slots from 'i_start' on. Returns the number of pairs found.
    """
    n_leaves, depth_max = rod_info.n_bvh_leaves[None], rod_info.bvh_depth[None]
    i_q = n_leaves + i_e
    q_min, q_max = rod_state.broadphase.nodes_min[i_q, i_b], rod_state.broadphase.nodes_max[i_q, i_b]
    i_n, depth, n_found = 1, 0, 0
    # A depth-first walk visits each node once at most, the bound sparing a loop of no fixed length on the device
    for _ in range(4 * n_leaves):
        # Only the edges after this one are looked for, so a subtree ending before it is skipped outright
        i_last = ((i_n + 1) << (depth_max - depth)) - 1 - n_leaves
        node_min, node_max = rod_state.broadphase.nodes_min[i_n, i_b], rod_state.broadphase.nodes_max[i_n, i_b]
        is_hit = i_last > i_e and (q_max - node_min).min() >= 0.0 and (node_max - q_min).min() >= 0.0
        if is_hit and i_n < n_leaves:
            i_n, depth = 2 * i_n, depth + 1
        else:
            if is_hit:
                i_e_b = i_n - n_leaves
                if i_e_b > i_e and func_is_rod_edge_pair_valid(i_e, i_e_b, rod_info):
                    if qd.static(is_filling):
                        i_c = i_start + n_found
                        if i_c < rod_state.edge_pairs.edges_idx.shape[0]:
                            rod_state.edge_pairs.edges_idx[i_c, i_b] = qd.Vector([i_e, i_e_b], dt=gs.qd_int)
                    n_found += 1
            # The node after a subtree is the next sibling of its deepest right-child ancestor: incrementing the index
            # carries through the trailing ones, and the trailing zeros of the result count the levels to go up
            i_next = i_n + 1
            shift = 31 - qd.math.clz(i_next & (-i_next))
            i_n, depth = i_next >> shift, depth - shift
            if i_n == 1:
                break
    return n_found


@qd.func
def func_update_rod_contact_candidates(rod_state: RodState, rod_info: RodInfo, errno: qd.Tensor):
    """Find the candidate pairs of edges of the rod-rod contacts of the substep, once the positions are integrated.

    The bounding boxes of the edges, grown by their radius and half of the margin, are the leaves of a hierarchy over
    the edges in index order, refit bottom-up. Each edge then finds the later edges overlapping it by walking the
    hierarchy, counting them first, so that each edge fills its own slots of the list of its environment: the list has
    no atomic appends and its order is the same in every run and on every backend. A list overflowing its capacity
    flags the environment, the candidates that fit being kept.
    """
    # The hierarchy is refit in two levels, which bounds the serial work of a thread by about the square root of the
    # number of edges: each subtree of half the depth computes the boxes of its leaves, then refits its nodes bottom-up,
    # then each environment refits the nodes above the subtrees. The leaves are the bounding boxes of the edges, and
    # the empty boxes of the leaves past the last edge. The positions of the vertices of the edges, from which the
    # projections of the substep are measured (see 'kernel_project_rod_contacts'), are saved with them, the vertices
    # shared by two edges being written twice with the same value
    for i_t, i_b in qd.ndrange(
        *rod_state.broadphase.subtrees_n_candidates.shape, axes=qd.static(eoa(rod_state.broadphase.nodes_min))
    ):
        n_leaves, depth_subtree = rod_info.n_bvh_leaves[None], rod_info.bvh_subtree_depth[None]
        n_subtrees = rod_state.broadphase.subtrees_n_candidates.shape[0]
        for i_l_ in range(1 << depth_subtree):
            i_l = (i_t << depth_subtree) + i_l_
            box_min = qd.Vector.one(gs.qd_float, 3) * gs.qd_float(np.inf)
            box_max = -qd.Vector.one(gs.qd_float, 3) * gs.qd_float(np.inf)
            if i_l < rod_info.edges.rod_idx.shape[0]:
                i_v_s, i_v_e = rod_info.edges.verts_idx[i_l]
                pos_s, pos_e = rod_state.verts.pos[i_v_s, i_b], rod_state.verts.pos[i_v_e, i_b]
                rod_state.verts.pos_broadphase[i_v_s, i_b] = pos_s
                rod_state.verts.pos_broadphase[i_v_e, i_b] = pos_e
                reach = 0.5 * (
                    rod_info.verts.radius[i_v_s] + rod_info.verts.radius[i_v_e] + rod_info.contact_margin[None]
                )
                box_min = qd.min(pos_s, pos_e) - reach
                box_max = qd.max(pos_s, pos_e) + reach
            rod_state.broadphase.nodes_min[n_leaves + i_l, i_b] = box_min
            rod_state.broadphase.nodes_max[n_leaves + i_l, i_b] = box_max
        # The nodes of the subtree in decreasing heap order within it, a child being refit before its parent: the node
        # of index i_m in the heap of the subtree lies at depth k below its root, the node of index (n_subtrees + i_t)
        # in the hierarchy, hence at index ((n_subtrees + i_t) << k) + i_m - (1 << k) in the hierarchy
        for i_m_ in range((1 << depth_subtree) - 1):
            i_m = (1 << depth_subtree) - 1 - i_m_
            k = 31 - qd.math.clz(i_m)
            i_n = ((n_subtrees + i_t) << k) + i_m - (1 << k)
            rod_state.broadphase.nodes_min[i_n, i_b] = qd.min(
                rod_state.broadphase.nodes_min[2 * i_n, i_b], rod_state.broadphase.nodes_min[2 * i_n + 1, i_b]
            )
            rod_state.broadphase.nodes_max[i_n, i_b] = qd.max(
                rod_state.broadphase.nodes_max[2 * i_n, i_b], rod_state.broadphase.nodes_max[2 * i_n + 1, i_b]
            )

    # The nodes above the subtrees, a child being refit before its parent
    for i_b in range(rod_state.verts.pos.shape[1]):
        rod_state.broadphase.is_stale[i_b] = False
        rod_state.broadphase.n_envs_fallback[None] = 0
        for i_n_ in range(rod_state.broadphase.subtrees_n_candidates.shape[0] - 1):
            i_n = rod_state.broadphase.subtrees_n_candidates.shape[0] - 1 - i_n_
            rod_state.broadphase.nodes_min[i_n, i_b] = qd.min(
                rod_state.broadphase.nodes_min[2 * i_n, i_b], rod_state.broadphase.nodes_min[2 * i_n + 1, i_b]
            )
            rod_state.broadphase.nodes_max[i_n, i_b] = qd.max(
                rod_state.broadphase.nodes_max[2 * i_n, i_b], rod_state.broadphase.nodes_max[2 * i_n + 1, i_b]
            )

    # Each edge counts the pairs it starts, then takes its slots of the list in increasing edge index, then writes them.
    # The order of the pairs of an environment is thus independent of the threads that run the walks
    for i_e, i_b in qd.ndrange(
        *rod_state.broadphase.edges_n_candidates.shape, axes=qd.static(eoa(rod_state.broadphase.edges_n_candidates))
    ):
        rod_state.broadphase.edges_n_candidates[i_e, i_b] = func_query_rod_bvh(
            i_e, i_b, i_start=0, rod_state=rod_state, rod_info=rod_info, is_filling=False
        )

    # The slots are counted in two levels, within the edges of each subtree, then over the subtrees, as the refit
    for i_t, i_b in qd.ndrange(
        *rod_state.broadphase.subtrees_n_candidates.shape,
        axes=qd.static(eoa(rod_state.broadphase.subtrees_n_candidates)),
    ):
        n_candidates = 0
        i_e_start = i_t << rod_info.bvh_subtree_depth[None]
        i_e_end = qd.min(
            i_e_start + (1 << rod_info.bvh_subtree_depth[None]), rod_state.broadphase.edges_n_candidates.shape[0]
        )
        for i_e in range(i_e_start, i_e_end):
            rod_state.broadphase.edges_candidates_start[i_e, i_b] = n_candidates
            n_candidates += rod_state.broadphase.edges_n_candidates[i_e, i_b]
        rod_state.broadphase.subtrees_n_candidates[i_t, i_b] = n_candidates

    for i_b in range(rod_state.broadphase.n_candidates.shape[0]):
        n_candidates = 0
        for i_t in range(rod_state.broadphase.subtrees_n_candidates.shape[0]):
            rod_state.broadphase.subtrees_candidates_start[i_t, i_b] = n_candidates
            n_candidates += rod_state.broadphase.subtrees_n_candidates[i_t, i_b]
        rod_state.broadphase.n_candidates[i_b] = n_candidates
        if n_candidates > rod_state.edge_pairs.edges_idx.shape[0]:
            errno[i_b] = errno[i_b] | RodErrorCode.OVERFLOW_ROD_CANDIDATES

    for i_e, i_b in qd.ndrange(
        *rod_state.broadphase.edges_n_candidates.shape, axes=qd.static(eoa(rod_state.broadphase.edges_n_candidates))
    ):
        i_t = i_e >> rod_info.bvh_subtree_depth[None]
        i_start = (
            rod_state.broadphase.subtrees_candidates_start[i_t, i_b]
            + rod_state.broadphase.edges_candidates_start[i_e, i_b]
        )
        func_query_rod_bvh(i_e, i_b, i_start, rod_state, rod_info, is_filling=True)

    # The slots past the candidates are free for the pairs outside of them (see 'func_project_rod_contacts')
    for i_c, i_b in qd.ndrange(
        *rod_state.edge_pairs.iter_claimed.shape, axes=qd.static(eoa(rod_state.edge_pairs.iter_claimed))
    ):
        if i_c >= rod_state.broadphase.n_candidates[i_b]:
            rod_state.edge_pairs.edges_idx[i_c, i_b] = qd.Vector([-1, -1], dt=gs.qd_int)
        rod_state.edge_pairs.iter_claimed[i_c, i_b] = -1


@no_grad
@qd.kernel(fastcache=True)
def kernel_update_rod_contact_candidates(rod_state: RodState, rod_info: RodInfo, errno: qd.Tensor):
    """Find the candidate pairs of edges of the substep (see func_update_rod_contact_candidates)."""
    func_update_rod_contact_candidates(rod_state, rod_info, errno)


@qd.func
def func_rod_edge_pair_penetration(i_e_a: int, i_e_b: int, i_b: int, rod_state: RodState, rod_info: RodInfo):
    """Return the closest points of the axes of two edges, the penetration of their capsules, the contact normal and
    the sum of the radii of the two edges.

    The closest points are given by their parameters along the first and the second edge, with whether each is held at
    an end of its edge (see func_closest_points_of_edges), and the normal points from the second edge to the first.
    Capsules whose bounding spheres are apart get a penetration of -1.
    """
    i_v_a1, i_v_a2 = rod_info.edges.verts_idx[i_e_a]
    i_v_b1, i_v_b2 = rod_info.edges.verts_idx[i_e_b]
    p_a1, p_a2 = rod_state.verts.pos[i_v_a1, i_b], rod_state.verts.pos[i_v_a2, i_b]
    p_b1, p_b2 = rod_state.verts.pos[i_v_b1, i_b], rod_state.verts.pos[i_v_b2, i_b]
    radius_a = 0.5 * (rod_info.verts.radius[i_v_a1] + rod_info.verts.radius[i_v_a2])
    radius_b = 0.5 * (rod_info.verts.radius[i_v_b1] + rod_info.verts.radius[i_v_b2])
    t, u = gs.qd_float(0.0), gs.qd_float(0.0)
    is_t_held, is_u_held = True, True
    penetration = gs.qd_float(-1.0)
    normal = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
    # The capsules overlap only if the spheres bounding them do, which spares the closest points of most pairs
    reach = 0.5 * ((p_a2 - p_a1).norm() + (p_b2 - p_b1).norm()) + radius_a + radius_b
    if (0.5 * (p_a1 + p_a2 - p_b1 - p_b2)).norm() < reach:
        t, u, is_t_held, is_u_held = func_closest_points_of_edges(p_a1, p_a2, p_b1, p_b2, rod_info.EPS[None])
        dist_vec = (p_a1 + t * (p_a2 - p_a1)) - (p_b1 + u * (p_b2 - p_b1))
        dist = dist_vec.norm()
        penetration = radius_a + radius_b - dist
        if dist > rod_info.EPS[None]:
            normal = dist_vec / dist
    return t, u, penetration, normal, is_t_held, is_u_held, radius_a + radius_b


@qd.func
def func_project_rod_edge_pair(
    i_e_a: int,
    i_e_b: int,
    i_c: int,
    i_iter: int,
    i_b: int,
    rod_state: RodState,
    rod_info: RodInfo,
    is_counting: qd.template(),
    is_exact: qd.template(),
):
    """Count the contact of a pair of edges whose capsules overlap at its vertices, or compute its correction.

    With `is_counting`, each vertex the contact moves adds its weight to its count of contacts ('n_contacts'). The
    weight rises from 0 at contact to 1 at a penetration of 'contact_count_depth' times the sum of the radii (1 %, see
    RodInfo), so that a pair entering or leaving contact changes the shares of the other contacts of its vertices
    smoothly rather than by a jump of the count, which would pump a mode of a knot whose light contacts cross zero
    penetration in step with it. Otherwise the two edges are pushed apart along the line joining their closest points by
    the impulse resolving the penetration of the pair alone, each of the four vertices moving by its inverse mass times
    its share in the impulse (see func_edge_pair_shares). 'i_c' is the slot of the pair in the list of candidates, and
    'i_iter' the index of the projection counted from the first one of the slot in the substep. The slot records the
    normal of the projection where the pair penetrates and adds up the normal impulse the two edges exchange, from which
    the friction of the substep follows (see func_project_rod_friction). With `is_exact`, the corrections add to the
    exact sums of the vertices ('dp_contact_sums'), and to 'dp_contact' directly otherwise, and so do the counts
    ('n_contacts_sums').
    """
    i_v_a1, i_v_a2 = rod_info.edges.verts_idx[i_e_a]
    i_v_b1, i_v_b2 = rod_info.edges.verts_idx[i_e_b]
    t, u, penetration, normal, is_t_held, is_u_held, radius_sum = func_rod_edge_pair_penetration(
        i_e_a, i_e_b, i_b, rod_state, rod_info
    )
    # A contact is resolved through the vertices owning its points, the nearer vertex of each edge: where both are
    # immovable (fixed or attached), only the far vertices could move, by the penetration over their weight in the
    # points, levering a free vertex next to a fixed one out of all proportion
    inv_mass_a1 = func_inverse_mass(i_v_a1, i_b, rod_state, rod_info)
    inv_mass_a2 = func_inverse_mass(i_v_a2, i_b, rod_state, rod_info)
    inv_mass_b1 = func_inverse_mass(i_v_b1, i_b, rod_state, rod_info)
    inv_mass_b2 = func_inverse_mass(i_v_b2, i_b, rod_state, rod_info)
    inv_mass_owner_a = qd.select(
        t < 0.5, inv_mass_a1, qd.select(t > 0.5, inv_mass_a2, qd.max(inv_mass_a1, inv_mass_a2))
    )
    inv_mass_owner_b = qd.select(
        u < 0.5, inv_mass_b1, qd.select(u > 0.5, inv_mass_b2, qd.max(inv_mass_b1, inv_mass_b2))
    )
    if inv_mass_owner_a + inv_mass_owner_b <= 0.0:
        penetration = gs.qd_float(-1.0)
    verts_idx = qd.Vector([i_v_a1, i_v_a2, i_v_b1, i_v_b2], dt=gs.qd_int)
    weights = qd.Vector([1.0 - t, t, 1.0 - u, u], dt=gs.qd_float)
    inv_masses = qd.Vector([inv_mass_a1, inv_mass_a2, inv_mass_b1, inv_mass_b2], dt=gs.qd_float)
    is_contact = penetration > 0.0 and (weights * weights).dot(inv_masses) > rod_info.EPS[None]
    weight_count = qd.min(penetration / (rod_info.contact_count_depth[None] * radius_sum), 1.0)
    if qd.static(is_counting):
        if is_contact:
            is_counted = func_edge_pair_counting_verts(weights, inv_masses, is_t_held, is_u_held)
            if qd.static(is_exact):
                # A runtime loop over the vertices keeps a single inlined copy of the bin updates
                for i_c_v in range(4):
                    if is_counted[i_c_v]:
                        func_carry_free_sum_add(verts_idx[i_c_v], i_b, weight_count, rod_state.verts.n_contacts_sums)
            else:
                # FIXME: quadrants (U6, not filed yet) - a runtime loop would keep one vertex's adjoint of the weight;
                # unrolled, the atomic adds the backward differentiates compile four times.
                for i_c_v in qd.static(range(4)):
                    if is_counted[i_c_v]:
                        qd.atomic_add(rod_state.verts.n_contacts[verts_idx[i_c_v], i_b], weight_count)
    else:
        impulse_normal = gs.qd_float(0.0)
        if is_contact:
            shares = func_edge_pair_shares(i_b, verts_idx, weights, weight_count, rod_state.verts.n_contacts)
            impulse_alone = penetration / (weights * weights).dot(inv_masses)
            impulse_normal = impulse_alone * (shares[0] + shares[1])
            rod_state.edge_pairs.normal[i_c, i_b] = normal
            impulse = impulse_alone * normal
            if qd.static(is_exact):
                func_add_edge_pair_sums(i_b, verts_idx, impulse, shares, inv_masses, rod_state.verts.dp_contact_sums)
            else:
                qd.atomic_add(rod_state.verts.dp_contact[i_v_a1, i_b], inv_masses[0] * shares[0] * impulse)
                qd.atomic_add(rod_state.verts.dp_contact[i_v_a2, i_b], inv_masses[1] * shares[1] * impulse)
                qd.atomic_sub(rod_state.verts.dp_contact[i_v_b1, i_b], inv_masses[2] * shares[2] * impulse)
                qd.atomic_sub(rod_state.verts.dp_contact[i_v_b2, i_b], inv_masses[3] * shares[3] * impulse)
        # The slot is the only one to write its sum, once per projection
        if i_iter == 0:
            rod_state.edge_pairs.impulse_normal[i_c, i_b] = impulse_normal
        else:
            rod_state.edge_pairs.impulse_normal[i_c, i_b] = (
                rod_state.edge_pairs.impulse_normal[i_c, i_b] + impulse_normal
            )


@qd.func
def func_project_rod_contacts(
    i_iter: qd.template(), rod_state: RodState, rod_info: RodInfo, rod_config: qd.template(), errno: qd.Tensor
):
    """Apply the corrections of the stretching constraints, and of the bending constraints before them where the
    projections resolve the bending (see func_stretching_and_bending_correction), then compute those of the rod-rod
    contacts.

    `i_iter` is the index of the projection in the substep, the argument of the kernel passed by reference: a copy of a
    runtime value at the top level of a kernel is a statement outside of its loops, which autodiff refuses.

    With a broadphase, the contacts are searched among its candidate pairs, and a vertex moved further than half of the
    margin from its position in the broadphase may bring a pair of edges outside of them into contact: in its
    environment, every such pair claims a free slot past the candidates at the first projection where its capsules
    overlap, and takes part in this projection and the next ones as a candidate does. No free slot found raises
    OVERFLOW_ROD_CANDIDATES (see RodErrorCode). Without a broadphase, every pair of edges that can collide is tested.

    The pairs sharing a vertex add their corrections up through atomics, whose order varies across threads. With
    `is_deterministic` (see RodConfig), they add to carry-free sums instead, which the vertices read in the next kernel,
    whatever the order (see func_last_projection_correction).
    """
    IS_EXACT = qd.static(rod_config.is_deterministic)
    # The slots a pair outside of the candidates probes before the list counts as full, and the odd multiplier mixing
    # the bits of its hash
    N_PROBES = qd.static(8)
    HASH_MULTIPLIER = qd.static(0x5BD1E995)
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        dp = func_stretching_and_bending_correction(i_v, i_b, rod_state, rod_config)
        pos = rod_state.verts.pos[i_v, i_b] + dp
        rod_state.verts.pos[i_v, i_b] = pos
        rod_state.verts.dp_substep[i_v, i_b] = rod_state.verts.dp_substep[i_v, i_b] + dp
        rod_state.verts.dp_contact[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        rod_state.verts.n_contacts[i_v, i_b] = 0
        # The sums are emptied before the contacts add to them, whatever a reversal left in them
        if qd.static(IS_EXACT):
            func_clear_verts_sums(i_v, i_b, rod_state.verts.dp_contact_sums)
            func_carry_free_sum_clear(i_v, i_b, rod_state.verts.n_contacts_sums)
        if qd.static(rod_config.has_broadphase):
            move = pos - rod_state.verts.pos_broadphase[i_v, i_b]
            if move.dot(move) > 0.25 * rod_info.contact_margin[None] * rod_info.contact_margin[None]:
                rod_state.broadphase.is_stale[i_b] = True
                rod_state.broadphase.n_envs_fallback[None] = rod_state.verts.pos.shape[1]

    # Two leaf boxes that overlap at the broadphase make the pair a candidate. A pair outside of them claims its slot at
    # the first projection where it penetrates, tested at the positions the contacts below project it at, so that its
    # normal impulse sums the same projections as it would as a candidate. Pairs that only come near take no slot, their
    # number growing with the length of the edges over their spacing. The slot is found by open addressing over the free
    # slots, keyed by the pair, a thread owning each pair: a pair finds the slot it claimed at an earlier projection
    # before any free one, every slot it probes before that having been claimed already. The loop runs over no
    # environment until one goes stale, and claims before the contacts below test the slots.
    if qd.static(rod_config.has_broadphase):
        for i_b, i_e_a, i_e_b in qd.ndrange(
            rod_state.broadphase.n_envs_fallback[None], rod_state.edges.theta.shape[0], rod_state.edges.theta.shape[0]
        ):
            if rod_state.broadphase.is_stale[i_b] and i_e_a < i_e_b:
                if func_is_rod_edge_pair_valid(i_e_a, i_e_b, rod_info):
                    if not func_is_rod_broadphase_overlap(i_e_a, i_e_b, i_b, rod_state, rod_info):
                        penetration = func_rod_edge_pair_penetration(i_e_a, i_e_b, i_b, rod_state, rod_info)[2]
                        if penetration > 0.0:
                            n_candidates = rod_state.broadphase.n_candidates[i_b]
                            n_slots_free = rod_state.edge_pairs.iter_claimed.shape[0] - n_candidates
                            is_claimed = False
                            if n_slots_free > 0:
                                # The pair hashed in 32 bits, wrapping around: its index among all the pairs alone
                                # maps the pairs of a regular pattern (the turns of a coil, every so many edges) to
                                # neighbouring slots, which the probes of a few pairs would fill
                                key = qd.cast(i_e_a, qd.u32) * qd.cast(
                                    rod_state.edges.theta.shape[0], qd.u32
                                ) + qd.cast(i_e_b, qd.u32)
                                key = (key ^ (key >> 16)) * qd.cast(HASH_MULTIPLIER, qd.u32)
                                key = key ^ (key >> 15)
                                i_slot_start = qd.cast(key % qd.cast(n_slots_free, qd.u32), qd.i32)
                                for i_probe in range(N_PROBES):
                                    if not is_claimed:
                                        i_c = n_candidates + (i_slot_start + i_probe) % n_slots_free
                                        edges_idx = rod_state.edge_pairs.edges_idx[i_c, i_b]
                                        if edges_idx[0] == i_e_a and edges_idx[1] == i_e_b:
                                            is_claimed = True
                                        elif (
                                            qd.atomic_cas(rod_state.edge_pairs.iter_claimed[i_c, i_b], -1, i_iter) == -1
                                        ):
                                            rod_state.edge_pairs.edges_idx[i_c, i_b] = qd.Vector(
                                                [i_e_a, i_e_b], dt=gs.qd_int
                                            )
                                            is_claimed = True
                            if not is_claimed:
                                errno[i_b] = errno[i_b] | RodErrorCode.OVERFLOW_ROD_CANDIDATES

    # The contacts are counted at the vertices before any computes its correction (see func_edge_pair_shares)
    for i_pass in qd.static(range(2)):
        if qd.static(i_pass == 1 and IS_EXACT):
            for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
                rod_state.verts.n_contacts[i_v, i_b] = func_carry_free_sum_read(
                    i_v, i_b, rod_state.verts.n_contacts_sums
                )
        for i_c, i_b in qd.ndrange(
            *rod_state.edge_pairs.impulse_normal.shape, axes=qd.static(eoa(rod_state.edge_pairs.impulse_normal))
        ):
            if qd.static(rod_config.has_broadphase):
                # A claimed slot counts its projections from the claim (see 'iter_claimed' in RodEdgePairsState)
                i_iter_claimed = rod_state.edge_pairs.iter_claimed[i_c, i_b]
                if i_c < rod_state.broadphase.n_candidates[i_b] or (i_iter_claimed >= 0 and i_iter_claimed <= i_iter):
                    i_e_a, i_e_b = rod_state.edge_pairs.edges_idx[i_c, i_b]
                    i_iter_slot = i_iter - qd.max(i_iter_claimed, 0)
                    func_project_rod_edge_pair(
                        i_e_a,
                        i_e_b,
                        i_c,
                        i_iter_slot,
                        i_b,
                        rod_state,
                        rod_info,
                        is_counting=i_pass == 0,
                        is_exact=IS_EXACT,
                    )
            else:
                i_e_a, i_e_b = rod_info.edge_pairs_idx[i_c]
                func_project_rod_edge_pair(
                    i_e_a, i_e_b, i_c, i_iter, i_b, rod_state, rod_info, is_counting=i_pass == 0, is_exact=IS_EXACT
                )


@reversed_with_atomic_sums
@qd.kernel(fastcache=True)
def kernel_project_rod_contacts(
    i_iter: int, rod_state: RodState, rod_info: RodInfo, rod_config: qd.template(), errno: qd.Tensor
):
    """Run a projection of the rod-rod contacts (see func_project_rod_contacts)."""
    func_project_rod_contacts(i_iter, rod_state, rod_info, rod_config, errno)


@qd.func
def func_project_rod_friction(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Apply the corrections of the last projection of the rod-rod contacts, then compute the friction of the contacts.

    Coulomb friction cancels the tangential displacement of the closest points of each pair of edges in contact over the
    substep, measured from the positions the substep started from, within the static friction coefficient times the
    normal impulse its edges exchanged over the projections of the substep ('impulse_normal' in RodEdgePairsState).
    Beyond it the pair slides, its tangential impulse capped at the kinetic coefficient times that impulse. The
    velocities follow from the positions at the end of the substep.

    The pairs are counted at the vertices before any computes its friction, and share their moves of the vertices as
    the projections do (see func_edge_pair_shares): a vertex moves by the average of what the friction of its pairs
    asks, and the two edges of a pair exchange opposite impulses, bounded by the normal impulse they exchanged. The
    pairs sharing a vertex add their corrections up through atomics, or into carry-free sums with `is_deterministic`
    (see func_friction_correction).
    """
    IS_EXACT = qd.static(rod_config.is_deterministic)
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        dp = func_last_projection_correction(i_v, i_b, rod_state, rod_config)
        rod_state.verts.pos[i_v, i_b] = rod_state.verts.pos[i_v, i_b] + dp
        rod_state.verts.dp_substep[i_v, i_b] = rod_state.verts.dp_substep[i_v, i_b] + dp
        rod_state.verts.dp_friction[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        rod_state.verts.n_friction_contacts[i_v, i_b] = 0
        if qd.static(IS_EXACT):
            func_clear_verts_sums(i_v, i_b, rod_state.verts.dp_friction_sums)

    for i_pass in qd.static(range(2)):
        for i_c, i_b in qd.ndrange(
            *rod_state.edge_pairs.impulse_normal.shape, axes=qd.static(eoa(rod_state.edge_pairs.impulse_normal))
        ):
            i_e_a, i_e_b = -1, -1
            if qd.static(rod_config.has_broadphase):
                if i_c < rod_state.broadphase.n_candidates[i_b] or rod_state.edge_pairs.iter_claimed[i_c, i_b] >= 0:
                    i_e_a, i_e_b = rod_state.edge_pairs.edges_idx[i_c, i_b]
            else:
                i_e_a, i_e_b = rod_info.edge_pairs_idx[i_c]
            if i_e_a >= 0:
                impulse_normal = rod_state.edge_pairs.impulse_normal[i_c, i_b]
                if impulse_normal > 0.0:
                    i_v_a1, i_v_a2 = rod_info.edges.verts_idx[i_e_a]
                    i_v_b1, i_v_b2 = rod_info.edges.verts_idx[i_e_b]
                    p_a1, p_a2 = rod_state.verts.pos[i_v_a1, i_b], rod_state.verts.pos[i_v_a2, i_b]
                    p_b1, p_b2 = rod_state.verts.pos[i_v_b1, i_b], rod_state.verts.pos[i_v_b2, i_b]
                    t, u, is_t_held, is_u_held = func_closest_points_of_edges(
                        p_a1, p_a2, p_b1, p_b2, rod_info.EPS[None]
                    )
                    verts_idx = qd.Vector([i_v_a1, i_v_a2, i_v_b1, i_v_b2], dt=gs.qd_int)
                    weights = qd.Vector([1.0 - t, t, 1.0 - u, u], dt=gs.qd_float)
                    inv_masses = qd.Vector(
                        [
                            func_inverse_mass(i_v_a1, i_b, rod_state, rod_info),
                            func_inverse_mass(i_v_a2, i_b, rod_state, rod_info),
                            func_inverse_mass(i_v_b1, i_b, rod_state, rod_info),
                            func_inverse_mass(i_v_b2, i_b, rod_state, rod_info),
                        ],
                        dt=gs.qd_float,
                    )
                    if (weights * weights).dot(inv_masses) > rod_info.EPS[None]:
                        if qd.static(i_pass == 0):
                            # Each contact counts 1, exactly in floating point whatever the order of the adds
                            is_counted = func_edge_pair_counting_verts(weights, inv_masses, is_t_held, is_u_held)
                            for i_c_v in range(4):
                                if is_counted[i_c_v]:
                                    qd.atomic_add(rod_state.verts.n_friction_contacts[verts_idx[i_c_v], i_b], 1.0)
                        else:
                            # The relative displacement of the closest points over the substep, each point keeping its
                            # place along its edge
                            disp = (
                                (1.0 - t) * rod_state.verts.dp_substep[i_v_a1, i_b]
                                + t * rod_state.verts.dp_substep[i_v_a2, i_b]
                                - (1.0 - u) * rod_state.verts.dp_substep[i_v_b1, i_b]
                                - u * rod_state.verts.dp_substep[i_v_b2, i_b]
                            )
                            # The tangent plane of the closest points the friction starts from, that of the last
                            # projection where the pair penetrated if their axes cross
                            normal = rod_state.edge_pairs.normal[i_c, i_b]
                            dist_vec = (p_a1 + t * (p_a2 - p_a1)) - (p_b1 + u * (p_b2 - p_b1))
                            dist = dist_vec.norm()
                            if dist > rod_info.EPS[None]:
                                normal = dist_vec / dist
                            disp_tangent = disp - disp.dot(normal) * normal
                            mu_s = 0.25 * (
                                rod_info.verts.mu_s[i_v_a1]
                                + rod_info.verts.mu_s[i_v_a2]
                                + rod_info.verts.mu_s[i_v_b1]
                                + rod_info.verts.mu_s[i_v_b2]
                            )
                            mu_k = 0.25 * (
                                rod_info.verts.mu_k[i_v_a1]
                                + rod_info.verts.mu_k[i_v_a2]
                                + rod_info.verts.mu_k[i_v_b1]
                                + rod_info.verts.mu_k[i_v_b2]
                            )
                            # The impulse the two edges exchange, bounded by the normal one
                            shares = func_edge_pair_shares(
                                i_b, verts_idx, weights, 1.0, rod_state.verts.n_friction_contacts
                            )
                            shares_sum = shares[0] + shares[1]
                            impulse = -disp_tangent / (weights * weights).dot(inv_masses) * shares_sum
                            # The fractions of the exchanged impulse each vertex takes, summing to one over each edge
                            fractions = shares / shares_sum
                            impulse_static_max = mu_s * impulse_normal
                            # The norm is taken only where the pair slides: its adjoint is not finite at a zero
                            # tangential displacement, which a pair sticking without any slip has. A kinetic
                            # coefficient above the static one never pushes the pair past the stop of its slip
                            if impulse.norm_sqr() > impulse_static_max * impulse_static_max:
                                impulse_norm = impulse.norm()
                                impulse = qd.min(mu_k * impulse_normal, impulse_norm) / impulse_norm * impulse
                            if qd.static(IS_EXACT):
                                func_add_edge_pair_sums(
                                    i_b, verts_idx, impulse, fractions, inv_masses, rod_state.verts.dp_friction_sums
                                )
                            else:
                                qd.atomic_add(
                                    rod_state.verts.dp_friction[i_v_a1, i_b], inv_masses[0] * fractions[0] * impulse
                                )
                                qd.atomic_add(
                                    rod_state.verts.dp_friction[i_v_a2, i_b], inv_masses[1] * fractions[1] * impulse
                                )
                                qd.atomic_sub(
                                    rod_state.verts.dp_friction[i_v_b1, i_b], inv_masses[2] * fractions[2] * impulse
                                )
                                qd.atomic_sub(
                                    rod_state.verts.dp_friction[i_v_b2, i_b], inv_masses[3] * fractions[3] * impulse
                                )


@reversed_with_atomic_sums
@qd.kernel(fastcache=True)
def kernel_project_rod_friction(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Compute the friction of the rod-rod contacts of the substep (see func_project_rod_friction)."""
    func_project_rod_friction(rod_state, rod_info, rod_config)


@qd.func
def func_finalize_rod_positions(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Apply the last correction of the rods, then update the reference frames and the velocities of the free vertices.

    The velocity of a vertex is its displacement over the substep, summed from the inertial step and the corrections
    ('dp_substep'), all small, rather than the difference of its positions at both ends of the substep. In single
    precision far from the origin, a position is rounded to the spacing of the floats there, and the difference of two
    positions would quantize the velocity to that spacing over the substep. The position itself is still rounded once
    per substep, so that a steady motion slower than about half that spacing per substep is lost or biased in the
    position while the velocity keeps its value. Double precision or a scene near the origin avoid it, and a full fix
    would carry the rounding residual of the position from one substep to the next.

    The last correction is the one of the contacts with the rigid geoms where the rods couple with them (see
    'LegacyCoupler.project_rod_rigid_contacts'), the last one of the rods otherwise (see func_friction_correction).
    """
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        dp = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(rod_config.has_rigid_contacts):
            dp = (
                rod_state.verts.dp_rigid_normal[i_v, i_b]
                + rod_state.verts.dp_rigid_overlap[i_v, i_b]
                + rod_state.verts.dp_rigid_friction[i_v, i_b]
                + rod_state.verts.dp_rigid_stick[i_v, i_b]
            )
        else:
            dp = func_friction_correction(i_v, i_b, rod_state, rod_config)
        # The position at the end of the substep is rounded once, from its start and its whole displacement, rather
        # than once per correction
        dp_substep = rod_state.verts.dp_substep[i_v, i_b] + dp
        rod_state.verts.pos[i_v, i_b] = rod_state.verts.pos_prev[i_v, i_b] + dp_substep
        rod_state.verts.dp_substep[i_v, i_b] = dp_substep

    # The reference frames follow the tangents of the edges by parallel transport
    for i_e, i_b in qd.ndrange(*rod_state.edges.theta.shape, axes=qd.static(eoa(rod_state.edges.theta))):
        i_v_s, i_v_e = rod_info.edges.verts_idx[i_e]
        t_prev = (rod_state.verts.pos_prev[i_v_e, i_b] - rod_state.verts.pos_prev[i_v_s, i_b]).normalized()
        t_next = (rod_state.verts.pos[i_v_e, i_b] - rod_state.verts.pos[i_v_s, i_b]).normalized()
        d1_ref, d2_ref = rod_state.edges.d1_ref[i_e, i_b], rod_state.edges.d2_ref[i_e, i_b]
        rod_state.edges.d1_ref_next[i_e, i_b] = func_parallel_transport(t_prev, t_next, d1_ref, rod_info.EPS[None])
        rod_state.edges.d2_ref_next[i_e, i_b] = func_parallel_transport(t_prev, t_next, d2_ref, rod_info.EPS[None])

    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        if func_is_free(i_v, i_b, rod_state):
            dp = rod_state.verts.dp_substep[i_v, i_b]
            # The moves of the rod alone out of the rigid geoms and back to where its contacts stick change no velocity
            if qd.static(rod_config.has_rigid_contacts):
                dp = dp - rod_state.verts.dp_rigid_overlap[i_v, i_b] - rod_state.verts.dp_rigid_stick[i_v, i_b]
            rod_state.verts.vel[i_v, i_b] = dp / rod_info.substep_dt[None]


@reversed_with_atomic_sums
@qd.kernel(fastcache=True)
def kernel_finalize_rod_positions(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Apply the last correction of the rods (see func_finalize_rod_positions)."""
    func_finalize_rod_positions(rod_state, rod_info, rod_config)


@qd.func
def func_finalize_rod_velocities(
    rod_state: RodState, links_state: LinksState, rod_info: RodInfo, rod_config: qd.template()
):
    """Apply the constraints of the vertices to the velocities, then commit the reference frames and the rest
    curvatures the substep computed.

    A fixed vertex ends the substep at rest, and a constrained one at the velocity of its target (see 'is_constrained'
    in RodVertsState).
    """
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        if not func_is_free(i_v, i_b, rod_state):
            vel = qd.Vector.zero(gs.qd_float, 3)
            i_l = rod_state.verts.link_idx[i_v, i_b]
            if rod_state.verts.is_constrained[i_v, i_b] and i_l >= 0:
                vel = func_vel_at_point(i_l, i_b, rod_state.verts.pos[i_v, i_b], links_state)
            rod_state.verts.vel[i_v, i_b] = vel

    # The edges turn by the twist the bending asked in the last projection
    for i_e, i_b in qd.ndrange(*rod_state.edges.theta.shape, axes=qd.static(eoa(rod_state.edges.theta))):
        rod_state.edges.d1_ref[i_e, i_b] = rod_state.edges.d1_ref_next[i_e, i_b]
        rod_state.edges.d2_ref[i_e, i_b] = rod_state.edges.d2_ref_next[i_e, i_b]
        if qd.static(rod_config.has_bending_projection):
            func_apply_bending_twist_step(i_e, i_b, rod_state, rod_info)

    for i_h, i_b in qd.ndrange(*rod_state.hinges.twist.shape, axes=qd.static(eoa(rod_state.hinges.twist))):
        for i_side in qd.static(range(2)):
            rod_state.hinges.kappa_rest[i_h, i_side, i_b] = rod_state.hinges.kappa_rest_next[i_h, i_side, i_b]


@reversed_with_atomic_sums
@qd.kernel(fastcache=True)
def kernel_finalize_rod_velocities(
    rod_state: RodState, links_state: LinksState, rod_info: RodInfo, rod_config: qd.template()
):
    """Apply the constraints of the vertices to the velocities (see func_finalize_rod_velocities)."""
    func_finalize_rod_velocities(rod_state, links_state, rod_info, rod_config)


# The kernels below capture the stages of a substep as graphs, in a scene without gradients (see
# 'RodSolver.substep_post_coupling')
@qd.kernel(graph=True, fastcache=True)
def kernel_update_rod_substep_velocities(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Compute the elastic forces of the rods, then integrate their velocities over a substep, captured as one graph.

    See func_compute_rod_forces and func_update_rod_velocities.
    """
    func_compute_rod_forces(rod_state, rod_info, rod_config)
    func_update_rod_velocities(rod_state, rod_info)


@qd.kernel(graph=True, fastcache=True)
def kernel_integrate_rod_substep(
    rod_state: RodState, links_state: LinksState, rod_info: RodInfo, rod_config: qd.template(), errno: qd.Tensor
):
    """Integrate the positions of the rods, then find the candidate pairs of edges of the substep, as one graph.

    See func_integrate_rod_positions and func_update_rod_contact_candidates.
    """
    func_integrate_rod_positions(rod_state, links_state, rod_info, rod_config)
    if qd.static(rod_config.has_broadphase):
        func_update_rod_contact_candidates(rod_state, rod_info, errno)


@qd.kernel(graph=True, fastcache=True)
def kernel_project_rod_iteration(
    i_iter: int,
    rod_state: RodState,
    rod_info: RodInfo,
    rod_config: qd.template(),
    project_stretching: bool,
    errno: qd.Tensor,
):
    """Run a projection of the rod-rod contacts, then the stretching constraints of the next one, as one graph.

    `i_iter` is the index of the projection in the substep, and `project_stretching` whether a projection follows
    (see func_project_rod_contacts and func_project_rod_stretching). Where the projections resolve some bending, the
    corrections of the stretching after it come first (see func_gather_rod_bending_stretching).
    """
    # The graph of the projection takes the stretching after the bending in its first loop, sparing a launch. The
    # kernels of the gradient chain cannot, autodiff refusing a loop reading the positions a later loop of the kernel
    # moves
    if qd.static(rod_config.has_bending_projection):
        func_gather_rod_bending_stretching(i_iter, rod_state, rod_info, rod_config)
    if qd.static(rod_config.has_edge_pairs):
        func_project_rod_contacts(i_iter, rod_state, rod_info, rod_config, errno)
    func_project_rod_stretching(rod_state, rod_info, rod_config, project_stretching)


@qd.kernel(graph=True, fastcache=True)
def kernel_project_rod_substep_friction(rod_state: RodState, rod_info: RodInfo, rod_config: qd.template()):
    """Compute the friction of the rod-rod contacts of the substep, as one graph (see func_project_rod_friction)."""
    func_project_rod_friction(rod_state, rod_info, rod_config)


@qd.kernel(graph=True, fastcache=True)
def kernel_finalize_rod_substep(
    rod_state: RodState, links_state: LinksState, rod_info: RodInfo, rod_config: qd.template()
):
    """Apply the last correction of the projections, then update the velocities and frames of the rods, as one graph.

    See func_finalize_rod_positions and func_finalize_rod_velocities.
    """
    func_finalize_rod_positions(rod_state, rod_info, rod_config)
    func_finalize_rod_velocities(rod_state, links_state, rod_info, rod_config)


@no_grad
@qd.kernel(fastcache=True)
def kernel_check_rod_finite(rod_state: RodState, errno: qd.Tensor):
    for i_v, i_b in qd.ndrange(*rod_state.verts.pos.shape, axes=qd.static(eoa(rod_state.verts.pos))):
        if not (qd_isfinite(rod_state.verts.pos[i_v, i_b]) and qd_isfinite(rod_state.verts.vel[i_v, i_b])):
            errno[i_b] = errno[i_b] | RodErrorCode.INVALID_VERTEX_NAN


@qd.kernel(fastcache=True)
def kernel_set_rod_verts_vector(
    verts_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    values: qd.types.ndarray(),
    rod_state: RodState,
    rod_config: qd.template(),
    is_pos: qd.template(),
):
    for i_v_, i_b_ in qd.ndrange(verts_idx.shape[1], envs_idx.shape[0]):
        i_v = verts_idx[i_b_, i_v_]
        i_b = envs_idx[i_b_]
        # The earlier occurrences of a repeated vertex are -1 (see 'drop_repeated_index')
        if i_v >= 0:
            # A vertex moved elsewhere sticks where it lands, rather than to the points of the geoms it stuck to
            if qd.static(is_pos and rod_config.has_rigid_contacts):
                rod_state.rigid_anchors.n_anchors[i_v, i_b] = 0
            for j in qd.static(range(3)):
                if qd.static(is_pos):
                    # A vertex placed has not moved over any substep since (see 'RodSolver.get_verts_substep_vel')
                    rod_state.verts.pos[i_v, i_b][j] = values[i_b_, i_v_, j]
                    rod_state.verts.pos_prev[i_v, i_b][j] = values[i_b_, i_v_, j]
                else:
                    # See 'is_fixed' and 'is_constrained' in RodVertsState
                    if not rod_state.verts.is_constrained[i_v, i_b]:
                        rod_state.verts.vel[i_v, i_b][j] = qd.select(
                            rod_state.verts.is_fixed[i_v, i_b], 0.0, values[i_b_, i_v_, j]
                        )


@qd.kernel(fastcache=True)
def kernel_transport_rod_frames(
    verts_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    is_vert_set: qd.types.ndarray(),
    rod_state: RodState,
    rod_info: RodInfo,
):
    """Carry the frames of the edges of the vertices set (see 'kernel_set_rod_verts_vector') to their new tangents.

    The frames are carried from the tangents they belong to, and the other edges keep theirs. `is_vert_set` is an empty
    mask of the vertices per environment of `envs_idx`, which the kernel fills.
    """
    for i_v_, i_b_ in qd.ndrange(verts_idx.shape[1], envs_idx.shape[0]):
        i_v = verts_idx[i_b_, i_v_]
        if i_v >= 0:
            is_vert_set[i_b_, i_v] = True
    for i_e, i_b_ in qd.ndrange(
        rod_state.edges.theta.shape[0], envs_idx.shape[0], axes=qd.static(eoa(rod_state.edges.theta))
    ):
        i_b = envs_idx[i_b_]
        i_v_s, i_v_e = rod_info.edges.verts_idx[i_e]
        d1_ref, d2_ref = rod_state.edges.d1_ref[i_e, i_b], rod_state.edges.d2_ref[i_e, i_b]
        d1_ref_next, d2_ref_next = d1_ref, d2_ref
        # The transport of a frame to the tangent it belongs to is the identity up to the rounding only, which would
        # otherwise move the frames of every rod by their rounding each time one is set
        if is_vert_set[i_b_, i_v_s] or is_vert_set[i_b_, i_v_e]:
            t_prev = d1_ref.cross(d2_ref).normalized()
            t_next = (rod_state.verts.pos[i_v_e, i_b] - rod_state.verts.pos[i_v_s, i_b]).normalized()
            d1_ref_next = func_parallel_transport(t_prev, t_next, d1_ref, rod_info.EPS[None])
            d2_ref_next = func_parallel_transport(t_prev, t_next, d2_ref, rod_info.EPS[None])
        rod_state.edges.d1_ref_next[i_e, i_b] = d1_ref_next
        rod_state.edges.d2_ref_next[i_e, i_b] = d2_ref_next


@qd.kernel(fastcache=True)
def kernel_commit_rod_frames(envs_idx: qd.types.ndarray(), rod_state: RodState):
    for i_e, i_b_ in qd.ndrange(
        rod_state.edges.theta.shape[0], envs_idx.shape[0], axes=qd.static(eoa(rod_state.edges.theta))
    ):
        i_b = envs_idx[i_b_]
        rod_state.edges.d1_ref[i_e, i_b] = rod_state.edges.d1_ref_next[i_e, i_b]
        rod_state.edges.d2_ref[i_e, i_b] = rod_state.edges.d2_ref_next[i_e, i_b]


@qd.kernel(fastcache=True)
def kernel_place_rod_verts_pos_prev(envs_idx: qd.types.ndarray(), rod_state: RodState):
    """Take the current positions of the vertices as those at the start of the last substep, which no substep moved
    them from since (see 'RodSolver.get_verts_substep_vel')."""
    for i_v, i_b_ in qd.ndrange(
        rod_state.verts.pos.shape[0], envs_idx.shape[0], axes=qd.static(eoa(rod_state.verts.pos))
    ):
        i_b = envs_idx[i_b_]
        rod_state.verts.pos_prev[i_v, i_b] = rod_state.verts.pos[i_v, i_b]


@qd.kernel(fastcache=True)
def kernel_set_rod_edges_theta(
    edges_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), theta: qd.types.ndarray(), rod_state: RodState
):
    for i_e_, i_b_ in qd.ndrange(edges_idx.shape[1], envs_idx.shape[0]):
        i_e = edges_idx[i_b_, i_e_]
        # See 'kernel_set_rod_verts_vector'
        if i_e >= 0:
            rod_state.edges.theta[i_e, envs_idx[i_b_]] = theta[i_b_, i_e_]


@qd.kernel(fastcache=True)
def kernel_set_rods_stiffness(
    rods_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    stiffness: qd.types.ndarray(),
    rod_state: RodState,
    i_kind: qd.template(),
):
    for i_r_, i_b_ in qd.ndrange(rods_idx.shape[1], envs_idx.shape[0]):
        i_r = rods_idx[i_b_, i_r_]
        i_b = envs_idx[i_b_]
        # See 'kernel_set_rod_verts_vector'
        if i_r >= 0:
            if qd.static(i_kind == 0):
                rod_state.rods.stretching_stiffness[i_r, i_b] = stiffness[i_b_, i_r_]
            elif qd.static(i_kind == 1):
                rod_state.rods.bending_stiffness[i_r, i_b] = stiffness[i_b_, i_r_]
            elif qd.static(i_kind == 2):
                rod_state.rods.twisting_stiffness[i_r, i_b] = stiffness[i_b_, i_r_]
            else:
                rod_state.rods.stretching_damping[i_r, i_b] = stiffness[i_b_, i_r_]


@qd.kernel(fastcache=True)
def kernel_set_rod_verts_fixed(
    verts_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), is_fixed: qd.types.ndarray(), rod_state: RodState
):
    for i_v_, i_b_ in qd.ndrange(verts_idx.shape[1], envs_idx.shape[0]):
        i_v = verts_idx[i_b_, i_v_]
        # See 'kernel_set_rod_verts_vector'
        if i_v >= 0:
            i_b = envs_idx[i_b_]
            rod_state.verts.is_fixed[i_v, i_b] = is_fixed[i_b_, i_v_]
            # A fixed vertex does not move, whatever its velocity was (see 'is_fixed' in RodVertsState)
            if is_fixed[i_b_, i_v_] and not rod_state.verts.is_constrained[i_v, i_b]:
                rod_state.verts.vel[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(fastcache=True)
def kernel_get_rod_verts_kinematic(
    verts_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), is_kinematic: qd.types.ndarray(), rod_state: RodState
):
    for i_v_, i_b_ in qd.ndrange(verts_idx.shape[1], envs_idx.shape[0]):
        i_v = verts_idx[i_b_, i_v_]
        i_b = envs_idx[i_b_]
        is_kinematic[i_b_, i_v_] = not func_is_free(i_v, i_b, rod_state)


@qd.kernel(fastcache=True)
def kernel_set_rod_verts_constraints(
    verts_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    link_idx: int,
    target_pos: qd.types.ndarray(),
    rod_state: RodState,
    is_constrained: bool,
):
    for i_v_, i_b_ in qd.ndrange(verts_idx.shape[1], envs_idx.shape[0]):
        i_v = verts_idx[i_b_, i_v_]
        i_b = envs_idx[i_b_]
        # See 'kernel_set_rod_verts_vector'
        if i_v >= 0:
            rod_state.verts.is_constrained[i_v, i_b] = is_constrained
            rod_state.verts.link_idx[i_v, i_b] = link_idx
            for j in qd.static(range(3)):
                rod_state.verts.target_pos[i_v, i_b][j] = target_pos[i_b_, i_v_, j]
            # See 'is_fixed' in RodVertsState
            if not is_constrained and rod_state.verts.is_fixed[i_v, i_b]:
                rod_state.verts.vel[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)


class RodsModel(NamedTuple):
    """The topology, the rest geometry, the masses and the initial state of the rods, which the build computes once to
    decide whether the projections resolve the bending, then fills the rods with (see 'RodSolver._compute_rods_model').

    The arrays run over all the vertices, edges or hinges of the scene, in the order of the rods. An index is global,
    -1 where the element lacks it (at the ends of an open rod).
    """

    # The number of vertices and of edges of each rod, and its material
    rods_n_verts: list[int]
    rods_n_edges: list[int]
    materials: list
    # The initial position of each vertex in m, whether its morph fixes it, its mass in kg, the rest lengths of the
    # edges setting it for a linear density, and the radius of its rod in m
    verts_pos: np.ndarray
    verts_is_fixed: np.ndarray
    verts_mass: np.ndarray
    verts_radius: np.ndarray
    # The edges ending and starting at each vertex, and the hinges of which it is the last, middle and first vertex
    verts_edges_idx: np.ndarray
    verts_hinges_idx: np.ndarray
    # The rod of each edge, its two vertices, and the hinges of which it is the second and the first edge
    edges_rod_idx: np.ndarray
    edges_verts_idx: np.ndarray
    edges_hinges_idx: np.ndarray
    # The rest length of each edge in m, from which the masses of a linear density and the rest lengths of the hinges
    # follow, its initial tangent and first director, its inertia about its tangent in kg m^2, and the polar moment of
    # area of the rod over the rest length of each of its two hinges, pi r^4 / (2 l) in m^3, zero for a hinge it lacks
    # (summed into 'hinges_polar_moment' in RodEdgesInfo)
    edges_rest_length: np.ndarray
    edges_tangent: np.ndarray
    edges_d1: np.ndarray
    edges_twist_inertia: np.ndarray
    edges_hinges_polar_moment: np.ndarray
    # The three vertices and the two edges of each hinge, its rest length in m (the mean of its edges), the rest
    # curvatures of its two sides in its material frames (the curvature binormal, dimensionless), and its rest twist in
    # rad
    hinges_verts_idx: np.ndarray
    hinges_edges_idx: np.ndarray
    hinges_rest_length: np.ndarray
    hinges_kappa_rest: np.ndarray
    hinges_rest_twist: np.ndarray


class RodSolver(GravityMixin, TimeBasedMixin, Solver):
    """
    Solver of the rods: discrete elastic rods with stretching, bending and twisting energies.

    Each substep integrates the velocities from the gradients of the elastic energies (symplectic Euler), exchanges
    impulses with the MPM materials the rods touch, integrates the positions, projects them on the stretching and rod-rod
    contact constraints, corrects them for the friction of the rod-rod contacts, projects them out of the rigid geoms
    that need coupling, then updates the velocities from the projected positions. The stretching of an extensible rod is
    a compliant, damped constraint of its projections, and that of an inextensible rod a rigid one.
    """

    entity_spec_cls: ClassVar[type[gs.entities.Spec]] = gs.entities.Rod

    # Its whole state lives in the arrays 'data' yields (see 'CheckpointMixin')
    is_checkpointable = True

    is_differentiable = True

    def __init__(self, sim: "Simulator", options) -> None:
        super().__init__(sim, options)

        self._n_pbd_iters = options.n_pbd_iters
        self._adjacent_gap = options.adjacent_gap
        self._contact_margin = options.contact_margin

        self.data_manager: RodData | None = None
        self.rod_info: RodInfo | None = None
        self.rod_state: RodState | None = None
        self.rod_config: RodConfig | None = None
        # The coupler projecting the rods out of the rigid geoms after their own projections, None if they do not
        # couple, and the geoms that need coupling
        self._rigid_coupler: "LegacyCoupler | None" = None
        self._rigid_geoms_idx = np.zeros((0,), dtype=gs.np_int)
        self._n_edge_pairs = 0
        self._n_edge_pair_candidates = 0
        self._has_broadphase = False
        self._n_bvh_leaves = 0
        self._bvh_subtree_depth = 0
        self._bvh_depth = 0
        # The rod of each edge and of each hinge, by which the energies sum per rod
        self._edges_rod_idx: torch.Tensor | None = None
        self._hinges_rod_idx: torch.Tensor | None = None
        # The mass of each vertex, the vertices of each hinge, and the factor turning the mass of the lightest free
        # vertex of a hinge into the largest bending stiffness its explicit force integrates stably at the substep (see
        # '_compute_bending_projection')
        self._verts_mass: torch.Tensor | None = None
        self._hinges_verts_idx: torch.Tensor | None = None
        self._hinges_bending_limit_scale: torch.Tensor | None = None

    def add_entity(
        self, idx: int, surface: Surface, spec: "gs.entities.Rod", desc: "EntityDescription | None" = None
    ) -> RodEntity:
        entity = RodEntity(
            scene=self._sim.scene,
            solver=self,
            surface=surface,
            idx=idx,
            rod_idx=self.n_rods,
            v_start=self.n_verts,
            e_start=self.n_edges,
            h_start=self.n_hinges,
            spec=spec,
        )
        self._entities.append(entity)
        return entity

    # ------------------------------------------------------------------------------------
    # ------------------------------------ build -----------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        edge_pairs_idx = np.zeros((0, 2), dtype=gs.np_int)
        if self.is_active:
            self._n_edge_pairs = self._count_edge_pairs()
            capacity = self._options.multiplier_contact_candidates * self.n_edges
            self._n_edge_pair_candidates = min(capacity, self._n_edge_pairs)
            self._has_broadphase = self._n_edge_pairs > capacity
            if self._has_broadphase:
                self._bvh_depth = int(np.ceil(np.log2(self.n_edges)))
                self._n_bvh_leaves = 1 << self._bvh_depth
                self._bvh_subtree_depth = self._bvh_depth // 2
            elif self._n_edge_pairs > 0:
                edge_pairs_idx = self._compute_edge_pairs()
        if self._contact_margin is None:
            self._contact_margin = max([entity.material.segment_radius for entity in self._entities], default=gs.EPS)

        # Local import: the couplers import the solvers (see 'FEMSolver')
        from genesis.engine.couplers import LegacyCoupler

        coupler = self._sim.coupler
        if self.is_active and isinstance(coupler, LegacyCoupler) and coupler.rigid_couplings[4]:
            self._rigid_geoms_idx = np.array(
                [
                    geom.idx
                    for entity in self._sim.rigid_solver.entities
                    for link in entity.links
                    for geom in link.geoms
                    if geom.needs_coup
                ],
                dtype=gs.np_int,
            )
            # Rods meet no rigid geom where none needs coupling
            if len(self._rigid_geoms_idx) > 0:
                self._rigid_coupler = coupler
        has_bending_projection, rods_model = False, None
        if self.is_active:
            rods_model = self._compute_rods_model()
            self._edges_rod_idx = torch.as_tensor(rods_model.edges_rod_idx, dtype=gs.tc_int, device=gs.device)
            self._hinges_rod_idx = self._edges_rod_idx[
                torch.as_tensor(rods_model.hinges_edges_idx[:, 0], device=gs.device)
            ]
            has_bending_projection = self._compute_bending_projection(rods_model)
        # The colors of the hinges of each rod (see func_bending_color): 3 for an open rod or a loop of a multiple of 3
        # hinges, 5 for a loop of 5, 4 for any other loop
        n_bending_colors = 0
        if has_bending_projection:
            n_bending_colors = max(
                3 if not entity.is_loop or entity.n_verts % 3 == 0 else 5 if entity.n_verts == 5 else 4
                for entity in self._entities
            )
        self.rod_config = RodConfig(
            has_edge_pairs=self._n_edge_pairs > 0,
            has_broadphase=self._has_broadphase,
            has_rigid_contacts=self._rigid_coupler is not None,
            n_rigid_contacts_per_vert=ROD_RIGID_CONTACTS_PER_VERT,
            is_deterministic=self.is_active and requires_deterministic_accumulation(),
            has_bending_projection=has_bending_projection,
            n_bending_colors=n_bending_colors,
        )

        # The units of the carry-free sums (see CarryFreeSums), in m for the corrections of the rod-rod contacts and of
        # their friction, which a vertex takes once per launch from each pair of edges in contact with one of its two
        # edges, for the weights of the rod-rod contacts of a vertex, in [0, 1], which it takes from the same pairs, and
        # for the weights of the contacts of the links, in [0, 1], which a link takes from at most
        # 'ROD_RIGID_CONTACTS_PER_VERT' contacts per vertex. A correction term is at most a few times the penetration
        # of a contact (a few radii) or the move of a vertex over a substep, far below 2^20, and the lowest units lie at
        # most at half the spacing of the floating-point positions from 8 mm on, and of the weights from 1 on.
        self._verts_sums_units = carry_free_sum_units(
            n_terms_max=2 * max(self.n_edges - 1, 1), value_max=2.0**20, unit_min=2.0**-60
        )
        self._counts_sums_units = carry_free_sum_units(
            n_terms_max=2 * max(self.n_edges - 1, 1), value_max=2.0, unit_min=2.0**-53
        )
        self._links_sums_units = carry_free_sum_units(
            n_terms_max=max(self.n_verts, 1) * ROD_RIGID_CONTACTS_PER_VERT, value_max=2.0, unit_min=2.0**-53
        )
        self.data_manager = RodData(self)
        self.rod_info = self.data_manager.rod_info
        self.rod_state = self.data_manager.rod_state
        self.register_errors(
            self.data_manager.errno,
            {
                RodErrorCode.INVALID_VERTEX_NAN: lambda: (
                    "NaN detected in rod states. Try reducing the time step size or adjusting simulation parameters."
                ),
                RodErrorCode.OVERFLOW_ROD_CANDIDATES: lambda: (
                    f"Exceeding max number of candidate pairs of rod edges ({self._n_edge_pair_candidates}), counting "
                    "the pairs found near each other at the start of a substep and those coming into contact during "
                    "it. Please increase the value of RodOptions' option 'multiplier_contact_candidates'."
                ),
                RodErrorCode.OVERFLOW_ROD_RIGID_CONTACTS: lambda: (
                    f"A vertex of the rods touches more than {ROD_RIGID_CONTACTS_PER_VERT} links of the rigid geoms "
                    "that need coupling at once, the most a vertex resolves with one contact per link. Please keep "
                    "fewer coupled links overlapping at any point a rod reaches."
                ),
            },
        )
        if self.is_active:
            self._init_rod_data(edge_pairs_idx, rods_model)
            self._build_gravity(self.rod_info.gravity)
        if self.rod_config.is_deterministic:
            if self.rod_config.has_edge_pairs:
                self.rod_state.verts.dp_contact_sums.bins_unit.from_numpy(self._verts_sums_units)
                self.rod_state.verts.dp_friction_sums.bins_unit.from_numpy(self._verts_sums_units)
                self.rod_state.verts.n_contacts_sums.bins_unit.from_numpy(self._counts_sums_units)
            if self.rod_config.has_rigid_contacts:
                self.rod_state.rigid_contacts.links_contacts_weight_sums.bins_unit.from_numpy(self._links_sums_units)
        if self.rod_config.has_rigid_contacts:
            self.rod_state.rigid_slots.geoms_idx.from_numpy(self._rigid_geoms_idx)
        # No vertex penetrates a geom before the first step, nor ever where no geom needs coupling, which skips the
        # projection recording the contacts (see 'RodConfig.has_rigid_contacts')
        if self.rod_state.verts.contact_geom_idx.shape:
            self.rod_state.verts.contact_geom_idx.fill(-1)
        for entity in self._entities:
            entity._build()

        self._is_built = True

    def _compute_bending_projection(self, rods_model: RodsModel) -> bool:
        """Return whether a rod would bend unstably by its explicit force at the substep, the projections then resolving
        the bending of every rod.

        The explicit bending of a hinge is stable while E < m l^3 / (pi r^4 dt^2) about (see the material), m being
        the mass of its lightest vertex not fixed, l the length of its edges, r the radius of the rod and dt the
        substep. The limit takes the shorter of its two edges twice, each at the shorter of its rest and initial
        lengths, and the rest length of the hinge once, at 0.75 times that substep, which keeps it below the measured
        limits, a twisting stiffness lowering them by adding its own forces on the vertices.
        """
        hinges_verts_idx, hinges_edges_idx = rods_model.hinges_verts_idx, rods_model.hinges_edges_idx
        # The force divides the stiffness by the rest length of the hinge, and its derivatives by the current lengths
        # of the edges, which a rod placed shorter than its rest length (see 'rest_length' of the morph) starts at and
        # lengthens from. The edges are taken at the shorter of their rest and initial lengths: a rod placed at its
        # rest length, or stretched beyond it, takes its rest lengths
        edges_init_length = np.linalg.norm(
            rods_model.verts_pos[rods_model.edges_verts_idx[:, 1]]
            - rods_model.verts_pos[rods_model.edges_verts_idx[:, 0]],
            axis=-1,
        )
        hinges_edges_length = np.minimum(rods_model.edges_rest_length, edges_init_length)[hinges_edges_idx]
        hinges_radius = rods_model.verts_radius[hinges_verts_idx[:, 1]]
        hinges_bending_limit_scale = (
            0.5625
            * hinges_edges_length.min(axis=-1) ** 2
            * rods_model.hinges_rest_length
            / (math.pi * hinges_radius**4 * self._substep_dt**2)
        )
        self._verts_mass = torch.as_tensor(rods_model.verts_mass, dtype=gs.tc_float, device=gs.device)
        self._hinges_verts_idx = torch.as_tensor(hinges_verts_idx, dtype=gs.tc_int, device=gs.device)
        self._hinges_bending_limit_scale = torch.as_tensor(
            hinges_bending_limit_scale, dtype=gs.tc_float, device=gs.device
        )
        verts_is_kinematic = torch.as_tensor(rods_model.verts_is_fixed, device=gs.device)
        rods_stiffness_max = self._compute_rods_explicit_bending_stiffness(verts_is_kinematic[None])[0]
        rods_stiffness = torch.tensor(
            [material.E for material in rods_model.materials], dtype=gs.tc_float, device=gs.device
        )
        return bool((rods_stiffness > rods_stiffness_max).any())

    def _compute_rods_explicit_bending_stiffness(self, verts_is_kinematic: torch.Tensor) -> torch.Tensor:
        """Return the largest bending stiffness of each rod in each environment that its explicit force integrates
        stably at the substep, given which vertices move kinematically.

        A hinge whose vertices all move kinematically sets no limit (see '_compute_bending_projection'). The flags of
        the vertices are of shape (n_envs, n_verts), and the stiffness of shape (n_envs, n_rods).
        """
        verts_mass = torch.where(verts_is_kinematic, math.inf, self._verts_mass)
        hinges_stiffness_max = self._hinges_bending_limit_scale * verts_mass[:, self._hinges_verts_idx].amin(dim=-1)
        rods_stiffness_max = torch.full(
            (verts_is_kinematic.shape[0], self.n_rods), math.inf, dtype=gs.tc_float, device=gs.device
        )
        hinges_rod_idx = self._hinges_rod_idx.expand_as(hinges_stiffness_max)
        return rods_stiffness_max.scatter_reduce(1, hinges_rod_idx, hinges_stiffness_max, "amin")

    def _check_verts_freed(self, verts_idx: torch.Tensor, envs_idx: torch.Tensor, is_fixed: torch.Tensor | None):
        """Raise an exception where freeing some vertices would leave a rod bending explicitly unstably at the substep.

        The projections resolving the bending allow any vertex to be freed (see
        '_compute_rods_explicit_bending_stiffness'). The vertices take the given fixed flags, of the shape of their
        indices, or lose their constraints for None.
        """
        if self.rod_config.has_bending_projection or (is_fixed is not None and is_fixed.all()):
            return
        # The flags are read as copies, which the proposed ones change without touching the state of the vertices,
        # whose setter runs only once they pass
        verts_is_fixed = qd_to_torch(self.rod_state.verts.is_fixed, transpose=True, copy=True)
        verts_is_constrained = qd_to_torch(self.rod_state.verts.is_constrained, transpose=True, copy=True)
        is_valid = verts_idx >= 0
        rows_verts_idx = verts_idx[is_valid]
        rows_envs_idx = envs_idx[:, None].expand_as(verts_idx)[is_valid]
        if is_fixed is None:
            verts_is_constrained[rows_envs_idx, rows_verts_idx] = False
        else:
            verts_is_fixed[rows_envs_idx, rows_verts_idx] = is_fixed.expand_as(verts_idx)[is_valid]
        rods_stiffness_max = self._compute_rods_explicit_bending_stiffness(verts_is_fixed | verts_is_constrained)
        rods_stiffness = qd_to_torch(self.rod_state.rods.bending_stiffness, transpose=True)
        if (rods_stiffness > rods_stiffness_max).any():
            gs.raise_exception(
                "Freeing these vertices makes the explicit bending of the rods unstable at the substep, which the "
                "scene resolves only if it is built with them free: free them in the morph, or take a shorter substep."
            )

    def _compute_edge_pairs(self) -> np.ndarray:
        """Return the pairs of edges that can collide, all of them but those of a rod closer than the adjacent gap."""
        rods_n_verts = np.array([entity.n_verts for entity in self._entities])
        rods_n_edges = np.array([entity.n_edges for entity in self._entities])
        rods_is_loop = np.array([entity.is_loop for entity in self._entities])
        edges_rod_idx = np.repeat(np.arange(self.n_rods), rods_n_edges)
        edges_local_idx = np.arange(self.n_edges) - np.repeat(np.cumsum(rods_n_edges) - rods_n_edges, rods_n_edges)
        edges_a, edges_b = np.triu_indices(self.n_edges, k=1)
        is_same_rod = edges_rod_idx[edges_a] == edges_rod_idx[edges_b]
        n_verts = rods_n_verts[edges_rod_idx[edges_a]]
        gap_forward = edges_local_idx[edges_b] - edges_local_idx[edges_a]
        is_loop = rods_is_loop[edges_rod_idx[edges_a]]
        gap = np.where(is_loop, np.minimum(gap_forward, n_verts - gap_forward), gap_forward)
        is_valid = ~is_same_rod | (gap >= self._adjacent_gap + 1)
        return np.stack([edges_a[is_valid], edges_b[is_valid]], axis=-1)

    def _count_edge_pairs(self) -> int:
        """Return how many pairs of edges can collide, all of them but those of a rod closer than the adjacent gap."""
        n_pairs = self.n_edges * (self.n_edges - 1) // 2
        for entity in self._entities:
            gaps_forward = np.arange(1, entity.n_edges)
            gaps = np.minimum(gaps_forward, entity.n_verts - gaps_forward) if entity.is_loop else gaps_forward
            # The number of pairs of edges of the rod at each forward gap
            n_pairs -= np.sum((entity.n_edges - gaps_forward)[gaps <= self._adjacent_gap])
        return int(n_pairs)

    def _compute_rods_model(self) -> RodsModel:
        """Return the topology, the rest geometry, the masses and the initial state of the rods.

        The build decides from them whether the projections resolve the bending (see '_compute_bending_projection'),
        then fills the rods with them (see '_init_rod_data').
        """
        topologies, verts_pos, edges_rest_length, edges_d1 = [], [], [], []
        verts_is_fixed, verts_mass, hinges_kappa_rest, hinges_rest_twist = [], [], [], []
        for entity in self._entities:
            n_verts, is_loop = entity.n_verts, entity.is_loop
            verts_local_idx = np.arange(n_verts)
            # The edge ending at, the edge starting at and the hinge centered on each vertex, -1 for none
            edge_end = verts_local_idx - 1
            edge_start = verts_local_idx.copy()
            hinge_center = verts_local_idx - 1
            if is_loop:
                edge_end %= n_verts
                hinge_center = verts_local_idx
            else:
                edge_start[-1] = hinge_center[-1] = -1
            hinges_vert = verts_local_idx[hinge_center >= 0]
            # The hinges centered on the previous and on the next vertex of each vertex
            hinge_center_prev, hinge_center_next = np.roll(hinge_center, 1), np.roll(hinge_center, -1)
            if not is_loop:
                hinge_center_prev[0] = hinge_center_next[-1] = -1
            edges_verts = np.stack([np.arange(entity.n_edges), (np.arange(entity.n_edges) + 1) % n_verts], axis=-1)
            hinges_verts = np.stack([(hinges_vert - 1) % n_verts, hinges_vert, (hinges_vert + 1) % n_verts], axis=-1)
            hinges_edges = edge_end[hinges_verts[:, 1:]]
            # The local indices of each kind of element, offset to global indices where valid
            for idx_local, start in (
                (np.stack([edge_end, edge_start], axis=-1), entity.e_start),
                (np.stack([hinge_center_prev, hinge_center, hinge_center_next], axis=-1), entity.h_start),
                (edges_verts, entity.v_start),
                (hinge_center[edges_verts], entity.h_start),
                (hinges_verts, entity.v_start),
                (hinges_edges, entity.e_start),
            ):
                topologies.append(np.where(idx_local >= 0, idx_local + start, -1))

            # The rest curvature of each side of a hinge follows from the frame of its edge on the rest shape, the
            # frames carried along it by parallel transport. The state starts from these frames, and the twist of each
            # hinge in them is its rest twist, so that a rod starts at rest (see compute_rod_frames). The rest geometry
            # is computed in double precision whatever the precision of the simulation, the frames being carried edge
            # to edge by a compiled loop typed for one precision
            pos = tensor_to_array(entity.init_positions, dtype=np.float64)
            edges = pos[edges_verts[:, 1]] - pos[edges_verts[:, 0]]
            edges_length = np.linalg.norm(edges, axis=-1)
            tangents = edges / edges_length[:, None]
            d1_rest, holonomy = compute_rod_frames(tangents, edges_length, is_loop, gs.EPS)
            hinges_tangent, hinges_d1 = tangents[hinges_edges], d1_rest[hinges_edges]
            t_s, t_e = hinges_tangent[:, 0], hinges_tangent[:, 1]
            kb = 2.0 * np.cross(t_s, t_e) / (1.0 + (t_s * t_e).sum(axis=-1, keepdims=True))
            kappa_rest = np.stack(
                [
                    (kb[:, None] * np.cross(hinges_tangent, hinges_d1)).sum(axis=-1),
                    -(kb[:, None] * hinges_d1).sum(axis=-1),
                ],
                axis=-1,
            )
            if entity.morph.rest_state == "straight":
                kappa_rest[:] = 0.0
            # The rest shape is the initial shape scaled to the rest length of the rod. The turning angles of the hinges
            # and the twist they share are those of the initial shape at any scale, so the rest curvatures and twists
            # follow from it unchanged, while the masses of a linear density follow the rest lengths.
            rod_edges_rest_length = edges_length
            if entity.morph.rest_length is not None:
                rod_edges_rest_length = edges_length * (entity.morph.rest_length / edges_length.sum())
            # The morph fixes every vertex for True, or the vertices of the given indices
            rod_verts_is_fixed = np.full(n_verts, entity.morph.fixed is True)
            if not isinstance(entity.morph.fixed, bool):
                rod_verts_is_fixed[list(entity.morph.fixed)] = True
            # The mass of each vertex, its share of the edges ending and starting at it for a linear density
            if entity.material.linear_density is None:
                rod_verts_mass = np.full(n_verts, entity.material.segment_mass)
            else:
                verts_edges = np.stack([edge_end, edge_start], axis=-1)
                verts_edges_length = np.where(verts_edges >= 0, rod_edges_rest_length[verts_edges], 0.0)
                rod_verts_mass = 0.5 * entity.material.linear_density * verts_edges_length.sum(axis=-1)
            verts_pos.append(pos)
            verts_is_fixed.append(rod_verts_is_fixed)
            verts_mass.append(rod_verts_mass)
            edges_rest_length.append(rod_edges_rest_length)
            edges_d1.append(d1_rest)
            hinges_kappa_rest.append(kappa_rest)
            hinges_rest_twist.append(holonomy * edges_length[hinges_edges].mean(axis=-1) / edges_length.sum())
        verts_is_fixed = np.concatenate(verts_is_fixed)
        hinges_kappa_rest, hinges_rest_twist = np.concatenate(hinges_kappa_rest), np.concatenate(hinges_rest_twist)

        n_kinds = 6
        (
            verts_edges_idx,
            verts_hinges_idx,
            edges_verts_idx,
            edges_hinges_idx,
            hinges_verts_idx,
            hinges_edges_idx,
        ) = [np.concatenate(topologies[i_kind::n_kinds]) for i_kind in range(n_kinds)]
        verts_pos, edges_d1 = np.concatenate(verts_pos), np.concatenate(edges_d1)
        edges_rest_length = np.concatenate(edges_rest_length)
        edges_tangent = verts_pos[edges_verts_idx[:, 1]] - verts_pos[edges_verts_idx[:, 0]]
        edges_tangent /= np.linalg.norm(edges_tangent, axis=-1, keepdims=True)
        rods_n_verts = [entity.n_verts for entity in self._entities]
        rods_n_edges = [entity.n_edges for entity in self._entities]
        materials = [entity.material for entity in self._entities]
        edges_rod_idx = np.repeat(np.arange(self.n_rods), rods_n_edges)
        verts_mass = np.concatenate(verts_mass)
        verts_radius = np.repeat([material.segment_radius for material in materials], rods_n_verts)
        # The twist inertia of a solid cylinder of the mass and radius of the edge, where the material leaves it unset
        edges_twist_inertia = (
            0.5 * verts_mass[edges_verts_idx].mean(axis=-1) * verts_radius[edges_verts_idx].mean(axis=-1) ** 2
        )
        for entity in self._entities:
            if entity.material.twist_inertia is not None:
                edges_twist_inertia[entity.e_start : entity.e_start + entity.n_edges] = entity.material.twist_inertia
        hinges_rest_length = edges_rest_length[hinges_edges_idx].mean(axis=-1)
        hinges_polar_moment = math.pi * verts_radius[hinges_verts_idx[:, 1]] ** 4 / (2.0 * hinges_rest_length)
        edges_hinges_polar_moment = np.where(edges_hinges_idx >= 0, hinges_polar_moment[edges_hinges_idx], 0.0)

        return RodsModel(
            rods_n_verts=rods_n_verts,
            rods_n_edges=rods_n_edges,
            materials=materials,
            verts_pos=verts_pos,
            verts_is_fixed=verts_is_fixed,
            verts_mass=verts_mass,
            verts_radius=verts_radius,
            verts_edges_idx=verts_edges_idx,
            verts_hinges_idx=verts_hinges_idx,
            edges_rod_idx=edges_rod_idx,
            edges_verts_idx=edges_verts_idx,
            edges_hinges_idx=edges_hinges_idx,
            edges_rest_length=edges_rest_length,
            edges_tangent=edges_tangent,
            edges_d1=edges_d1,
            edges_twist_inertia=edges_twist_inertia,
            edges_hinges_polar_moment=edges_hinges_polar_moment,
            hinges_verts_idx=hinges_verts_idx,
            hinges_edges_idx=hinges_edges_idx,
            hinges_rest_length=hinges_rest_length,
            hinges_kappa_rest=hinges_kappa_rest,
            hinges_rest_twist=hinges_rest_twist,
        )

    def _init_rod_data(self, edge_pairs_idx: np.ndarray, model: RodsModel):
        """Fill the topology, the rest geometry, the material and the initial state of the rods, from their model (see
        '_compute_rods_model')."""
        (
            rods_n_verts,
            rods_n_edges,
            materials,
            verts_pos,
            verts_is_fixed,
            verts_mass,
            verts_radius,
            verts_edges_idx,
            verts_hinges_idx,
            edges_rod_idx,
            edges_verts_idx,
            edges_hinges_idx,
            edges_rest_length,
            edges_tangent,
            edges_d1,
            edges_twist_inertia,
            edges_hinges_polar_moment,
            hinges_verts_idx,
            hinges_edges_idx,
            hinges_rest_length,
            hinges_kappa_rest,
            hinges_rest_twist,
        ) = model
        info, state = self.rod_info, self.rod_state
        for array, value, dtype in (
            (info.rods.n_edges, rods_n_edges, gs.tc_int),
            (info.rods.is_loop, [entity.is_loop for entity in self._entities], gs.tc_bool),
            (info.rods.is_inextensible, [material.inextensible for material in materials], gs.tc_bool),
            (info.rods.plastic_yield, [material.plastic_yield for material in materials], gs.tc_float),
            (info.rods.plastic_creep, [material.plastic_creep for material in materials], gs.tc_float),
            (info.verts.rod_idx, np.repeat(np.arange(self.n_rods), rods_n_verts), gs.tc_int),
            (info.verts.edges_idx, verts_edges_idx, gs.tc_int),
            (info.verts.hinges_idx, verts_hinges_idx, gs.tc_int),
            (info.verts.mass, verts_mass, gs.tc_float),
            (info.verts.radius, verts_radius, gs.tc_float),
            (info.verts.mu_s, np.repeat([m.static_friction for m in materials], rods_n_verts), gs.tc_float),
            (info.verts.mu_k, np.repeat([m.kinetic_friction for m in materials], rods_n_verts), gs.tc_float),
            (info.verts.restitution, np.repeat([m.restitution for m in materials], rods_n_verts), gs.tc_float),
            (info.verts.mpm_friction, np.repeat([m.mpm_friction for m in materials], rods_n_verts), gs.tc_float),
            (info.edges.rod_idx, edges_rod_idx, gs.tc_int),
            (info.edges.verts_idx, edges_verts_idx, gs.tc_int),
            (info.edges.hinges_idx, edges_hinges_idx, gs.tc_int),
            (info.edges.rest_length, edges_rest_length, gs.tc_float),
            (info.edges.twist_inertia, edges_twist_inertia, gs.tc_float),
            (info.edges.hinges_polar_moment, edges_hinges_polar_moment.sum(axis=-1), gs.tc_float),
            (info.hinges.verts_idx, hinges_verts_idx, gs.tc_int),
            (info.hinges.edges_idx, hinges_edges_idx, gs.tc_int),
            (info.hinges.rest_length, hinges_rest_length, gs.tc_float),
            (info.hinges.rest_twist, hinges_rest_twist, gs.tc_float),
            (state.verts.pos, verts_pos, gs.tc_float),
            (state.verts.pos_prev, verts_pos, gs.tc_float),
            (state.verts.is_fixed, verts_is_fixed, gs.tc_bool),
            (state.verts.link_idx, np.full(self.n_verts, -1), gs.tc_int),
            (state.edges.d1_ref, edges_d1, gs.tc_float),
            (state.edges.d2_ref, np.cross(edges_tangent, edges_d1), gs.tc_float),
            (state.hinges.kappa_rest, hinges_kappa_rest, gs.tc_float),
            (state.rods.stretching_stiffness, [material.K for material in materials], gs.tc_float),
            (state.rods.bending_stiffness, [material.E for material in materials], gs.tc_float),
            (state.rods.twisting_stiffness, [material.G for material in materials], gs.tc_float),
            (state.rods.stretching_damping, [material.stretching_damping for material in materials], gs.tc_float),
        ):
            tensor = torch.as_tensor(value, dtype=dtype, device=gs.device)
            # The arrays of every environment start from the same values, the environment being their last index
            if len(array.shape) > 1:
                i_env = len(array.shape) - 1
                tensor = tensor.unsqueeze(i_env).expand(*array.shape, *tensor.shape[i_env:])
            qd_from_torch(array, tensor)
        if not self._has_broadphase and self._n_edge_pairs > 0:
            qd_from_torch(info.edge_pairs_idx, torch.as_tensor(edge_pairs_idx, dtype=gs.tc_int, device=gs.device))

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def substep_pre_coupling(self):
        if not self.is_active:
            return
        # A scene tracking gradients launches the kernels one by one (see 'substep_post_coupling')
        if self._requires_grad:
            kernel_compute_rod_forces(self.rod_state, self.rod_info, self.rod_config)
            kernel_update_rod_velocities(self.rod_state, self.rod_info)
        else:
            kernel_update_rod_substep_velocities(self.rod_state, self.rod_info, self.rod_config)

    def substep_post_coupling(self):
        if not self.is_active:
            return
        # A step is bound by the launches of its kernels, which a graph per stage of the substep replays at almost no
        # cost per loop. The projections take a graph each rather than a loop on the device, whose passes cost more
        # than the launches.
        # FIXME: quadrants#946 - a graph refuses the ndarrays that own a gradient, so a scene tracking gradients
        # launches the kernels one by one, which the backward pass reverses one by one too (see 'LaunchRecorder').
        links_state = self._sim.rigid_solver.dyn_state.links
        if self._requires_grad:
            kernel_integrate_rod_positions(self.rod_state, links_state, self.rod_info, self.rod_config)
            if self.rod_config.has_broadphase:
                kernel_update_rod_contact_candidates(self.rod_state, self.rod_info, self.data_manager.errno)
            self._project_bending(0)
            # See kernel_project_rod_stretching_atomic
            if self.rod_config.is_deterministic:
                kernel_stretching = kernel_project_rod_stretching
            else:
                kernel_stretching = kernel_project_rod_stretching_atomic
            for i_iter in range(self._n_pbd_iters):
                if self.rod_config.has_edge_pairs:
                    kernel_project_rod_contacts(
                        i_iter, self.rod_state, self.rod_info, self.rod_config, self.data_manager.errno
                    )
                if i_iter < self._n_pbd_iters - 1:
                    kernel_stretching(self.rod_state, self.rod_info, self.rod_config)
                    self._project_bending(i_iter + 1)
            if self.rod_config.has_edge_pairs:
                kernel_project_rod_friction(self.rod_state, self.rod_info, self.rod_config)
        else:
            kernel_integrate_rod_substep(
                self.rod_state, links_state, self.rod_info, self.rod_config, self.data_manager.errno
            )
            self._project_bending(0)
            for i_iter in range(self._n_pbd_iters):
                kernel_project_rod_iteration(
                    i_iter,
                    self.rod_state,
                    self.rod_info,
                    self.rod_config,
                    project_stretching=i_iter < self._n_pbd_iters - 1,
                    errno=self.data_manager.errno,
                )
                if i_iter < self._n_pbd_iters - 1:
                    self._project_bending(i_iter + 1)
            if self.rod_config.has_edge_pairs:
                kernel_project_rod_substep_friction(self.rod_state, self.rod_info, self.rod_config)
        if self.rod_config.has_rigid_contacts:
            self._rigid_coupler.project_rod_rigid_contacts()
        if self._requires_grad:
            kernel_finalize_rod_positions(self.rod_state, self.rod_info, self.rod_config)
            kernel_finalize_rod_velocities(self.rod_state, links_state, self.rod_info, self.rod_config)
        else:
            kernel_finalize_rod_substep(self.rod_state, links_state, self.rod_info, self.rod_config)
        # The state is checked once per step, at its last substep
        if self._sim.cur_substep_global % self._substeps == self._substeps - 1:
            kernel_check_rod_finite(self.rod_state, self.data_manager.errno)

    def _project_bending(self, i_iter: int):
        """Project the bending of the hinges one color after the other where the projections resolve the bending, and,
        in the gradient chain, compute the corrections of the stretching from the positions they leave (see
        func_project_rod_bending and kernel_project_rod_iteration).

        `i_iter` is the index of the projection in the substep.
        """
        if not self.rod_config.has_bending_projection:
            return
        # See 'substep_post_coupling'
        if self._requires_grad:
            for i_color in range(self.rod_config.n_bending_colors):
                kernel_project_rod_bending(i_color, self.rod_state, self.rod_info)
            kernel_gather_rod_bending_stretching(i_iter, self.rod_state, self.rod_info, self.rod_config)
        else:
            for i_color in range(self.rod_config.n_bending_colors):
                kernel_project_rod_substep_bending(i_color, self.rod_state, self.rod_info)

    # ------------------------------------------------------------------------------------
    # ------------------------------ differentiable simulation ---------------------------
    # ------------------------------------------------------------------------------------

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from iter_data(self, "rod_config")
        yield from iter_data(self.data_manager, "rod_info")
        yield from iter_data(self.data_manager, "rod_state")
        yield from iter_data(self.data_manager, "errno", DataKind.STATE)

    def reset_grad(self):
        if self._requires_grad:
            qd_zero_grad(self.rod_state)

    def load_checkpoint(self, checkpoint, *, boundary_only=False, envs_idx=None):
        super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        # The restored vertices have not moved over any substep since, which the replay of a step overwrites at once
        # (see 'get_verts_substep_vel')
        if self.is_active:
            # The kernel reads the positions once the restore wrote them (see 'fill_data')
            if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
                torch.mps.synchronize()
            kernel_place_rod_verts_pos_prev(self._sim.sanitize_envs_idx(envs_idx), self.rod_state)

    # ------------------------------------------------------------------------------------
    # --------------------------------------- io -----------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    @mutates(StateChange.GEOMETRY)
    def set_verts_pos(self, pos, verts_idx=None, envs_idx=None):
        """
        Set the position of some vertices of the rods.

        The reference frames of the edges of the vertices set follow their new tangents by parallel transport, so that
        the twist of the rods is preserved, and the other edges keep theirs. A vertex moved on a rigid geom sticks to
        it where it lands, its friction forgetting where it stuck before. The explicit bending chosen at build holds
        while the edges stay longer than about 0.75 times their rest or initial lengths, the shorter (see 'E' of the
        material): positions compressing a rod further can make it bend unstably.

        Parameters
        ----------
        pos : array_like, shape ([M,] [N,] 3)
            The position of each vertex, in meters.
        verts_idx : None | int | array_like, shape ([M,] N), optional
            Global index of the vertices, once for every environment or one row per environment. If None, all vertices
            will be considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        pos, verts_idx, envs_idx = self._sanitize_io_variables(
            pos, verts_idx, self.n_verts, "verts_idx", envs_idx, (3,), batched_idx=True
        )
        kernel_set_rod_verts_vector(verts_idx, envs_idx, pos, self.rod_state, self.rod_config, is_pos=True)
        is_vert_set = torch.zeros((len(envs_idx), self.n_verts), dtype=gs.tc_bool, device=gs.device)
        kernel_transport_rod_frames(verts_idx, envs_idx, is_vert_set, self.rod_state, self.rod_info)
        kernel_commit_rod_frames(envs_idx, self.rod_state)
        self.clear_errno(envs_idx)

    @gs.assert_built
    @mutates(StateChange.DYNAMICS)
    def set_verts_vel(self, vel, verts_idx=None, envs_idx=None):
        """
        Set the velocity of some vertices of the rods, in m/s (see 'set_verts_pos' for the arguments).

        A free vertex takes the value given. A fixed vertex gets zero velocity whatever the value, and a constrained one,
        fixed or not, keeps its own (see 'is_fixed' and 'is_constrained' in RodVertsState), so that the rods and the MPM
        materials it touches see it move as it does.
        """
        vel, verts_idx, envs_idx = self._sanitize_io_variables(
            vel, verts_idx, self.n_verts, "verts_idx", envs_idx, (3,), batched_idx=True
        )
        kernel_set_rod_verts_vector(verts_idx, envs_idx, vel, self.rod_state, self.rod_config, is_pos=False)
        self.clear_errno(envs_idx)

    @gs.assert_built
    @mutates(StateChange.GEOMETRY)
    def set_edges_theta(self, theta, edges_idx=None, envs_idx=None):
        """Set the twist angle of the material frame of some edges about their tangent, in radians (see
        'RodEntity.set_edges_theta' for the twist it sets)."""
        theta, edges_idx, envs_idx = self._sanitize_io_variables(
            theta, edges_idx, self.n_edges, "edges_idx", envs_idx, batched_idx=True
        )
        kernel_set_rod_edges_theta(edges_idx, envs_idx, theta, self.rod_state)

    def get_verts_pos(self, verts_idx=None, envs_idx=None):
        """Get the position of some vertices of the rods, in meters (see 'set_verts_pos')."""
        tensor = self._read_data(self.rod_state.verts.pos, envs_idx, verts_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_verts_vel(self, verts_idx=None, envs_idx=None):
        """Get the velocity of some vertices of the rods, in m/s (see 'set_verts_pos')."""
        tensor = self._read_data(self.rod_state.verts.vel, envs_idx, verts_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_verts_substep_vel(self, verts_idx=None, envs_idx=None):
        """
        Get the velocity at which some vertices of the rods moved over the last substep, in m/s: their displacement over
        that substep divided by its duration (see 'set_verts_pos' for the arguments).

        It differs from the velocity the dynamics keep ('get_verts_vel') where a rigid geom holds a vertex. The moves of
        the rod alone out of the rigid geoms and back to where its contacts stick change no velocity, so that a vertex
        pressed into a geom at every substep, by the rod-rod contacts or the rest of its rod, keeps the velocity of the
        press while these moves hold it in place (the phantom velocity, L9 of DLO-Solver's KNOWN-LIMITATIONS). The
        velocity read here is then about zero. For a constrained vertex, it is the motion of its target over the
        substep, the jump of a vertex attached to a target away from it included. A vertex placed by the build,
        'set_verts_pos' or a restore of the state has not moved over any substep since, and reads zero until the next
        step.

        It is differentiable, from the positions at the end of the step and at the start of its last substep.
        """
        pos, pos_prev = self._read_data((self.rod_state.verts.pos, self.rod_state.verts.pos_prev), envs_idx, verts_idx)
        tensor = (pos - pos_prev) / self._substep_dt
        return tensor[0] if self.n_envs == 0 else tensor

    def get_edges_theta(self, edges_idx=None, envs_idx=None):
        """Get the twist angle of the material frame of some edges, in radians (see 'set_edges_theta')."""
        tensor = self._read_data(self.rod_state.edges.theta, envs_idx, edges_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    @gs.assert_built
    @mutates()
    def set_rods_stiffness(self, stiffness, rods_idx=None, envs_idx=None, *, kind: int):
        """
        Set the stretching (kind 0), bending (kind 1) or twisting (kind 2) stiffness of some rods, in Pa, or their
        stretching damping (kind 3), in Pa s.

        The stiffness is part of the state rather than of the model, so that a differentiable rollout carries its
        gradient back to the values given here. A reset of the scene restores it with the rest of the state. A negative
        value raises an exception, as it does in the material.
        """
        assert 0 <= kind <= 3
        stiffness, rods_idx, envs_idx = self._sanitize_io_variables(
            stiffness, rods_idx, self.n_rods, "rods_idx", envs_idx, batched_idx=True
        )
        # A negative stiffness or damping can cancel the denominator of the stretching projection (see
        # 'func_gather_stretching')
        if (stiffness < 0.0).any():
            gs.raise_exception("The stiffness and the stretching damping of the rods must be non-negative.")
        # The scene decides at build whether the projections resolve the bending (see '_compute_bending_projection'),
        # which a rod stiffer than its explicit bending integrates stably would need
        if kind == 1 and not self.rod_config.has_bending_projection:
            verts_is_kinematic = torch.atleast_2d(self.get_verts_kinematic())
            rods_stiffness_max = self._compute_rods_explicit_bending_stiffness(verts_is_kinematic)
            if (stiffness > rods_stiffness_max[envs_idx[:, None], rods_idx]).any():
                gs.raise_exception(
                    "This bending stiffness makes the explicit bending of the rods unstable at the substep, which the "
                    "scene resolves only if it is built with such a stiffness: give it to the material, or take a "
                    "shorter substep."
                )
        kernel_set_rods_stiffness(rods_idx, envs_idx, stiffness, self.rod_state, i_kind=kind)

    def get_rods_stiffness(self, rods_idx=None, envs_idx=None, *, kind: int):
        """Get the stretching, bending or twisting stiffness or the stretching damping of some rods (see
        'set_rods_stiffness')."""
        assert 0 <= kind <= 3
        array = (
            self.rod_state.rods.stretching_stiffness,
            self.rod_state.rods.bending_stiffness,
            self.rod_state.rods.twisting_stiffness,
            self.rod_state.rods.stretching_damping,
        )[kind]
        tensor = self._read_data(array, envs_idx, rods_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    @gs.assert_built
    @mutates()
    def set_verts_fixed(self, fixed, verts_idx=None, envs_idx=None):
        """
        Set whether some vertices of the rods are fixed, keeping their position at zero velocity.

        Fixing a vertex sets its velocity to zero, unless it is constrained (see 'is_fixed' in RodVertsState), and a
        vertex released starts at rest. This is part of the state, which a differentiable rollout may change between
        two steps, and which `scene.reset()` restores as registered: the vertices the morphs fix (see
        'RodMixin.fixed'), unless a state was registered since with `scene.reset(state)`. A rod fixed at the same
        vertices in every rollout takes them from its morph.
        """
        fixed, verts_idx, envs_idx = self._sanitize_io_variables(
            fixed, verts_idx, self.n_verts, "verts_idx", envs_idx, dtype=gs.tc_bool, batched_idx=True
        )
        self._check_verts_freed(verts_idx, envs_idx, fixed)
        kernel_set_rod_verts_fixed(verts_idx, envs_idx, fixed, self.rod_state)

    def get_verts_kinematic(self, verts_idx=None, envs_idx=None):
        """
        Get whether some vertices of the rods move kinematically, fixed or constrained to a target.

        Parameters
        ----------
        verts_idx : None | int | array_like, shape ([M,] N), optional
            Global index of the vertices, once for every environment or one row per environment (see 'set_verts_pos').
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to read. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        is_kinematic : torch.Tensor, shape ([M,] N)
            Whether each vertex is fixed or constrained, in each environment.
        """
        is_kinematic, verts_idx, envs_idx = self._sanitize_io_variables(
            None, verts_idx, self.n_verts, "verts_idx", envs_idx, dtype=gs.tc_bool, batched_idx=True
        )
        kernel_get_rod_verts_kinematic(verts_idx, envs_idx, is_kinematic, self.rod_state)
        return is_kinematic[0] if self.n_envs == 0 else is_kinematic

    @gs.assert_built
    @mutates()
    def set_vertex_constraints(self, verts_idx=None, target_poss=None, link_idx=-1, envs_idx=None):
        """
        Constrain some vertices of the rods to target positions, or to follow a rigid link.

        A constrained vertex moves with its target from the next substep on, jumping there if it stands elsewhere, at
        the velocity of the link at the target where it follows one. See 'is_constrained' in RodVertsState for its
        velocity once released by 'remove_vertex_constraints'.

        The constraints are part of the state: a differentiable rollout may attach or release vertices between two
        steps, its gradient flowing back to the targets, the vertex positions and the link pose and velocity they are
        computed from, and a reset of the scene restores the constraints of its initial state.

        Parameters
        ----------
        verts_idx : None | int | array_like, shape ([M,] N), optional
            Global index of the vertices (see 'set_verts_pos'). If None, all vertices will be considered.
        target_poss : None | array_like, shape ([M,] [N,] 3), optional
            Target position of each vertex. If None, the current positions are used. Defaults to None.
        link_idx : int, optional
            Global index of the rigid link the vertices follow, keeping their offset to it, or -1 for none.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        is_target_current = target_poss is None
        target_poss, verts_idx, envs_idx = self._sanitize_io_variables(
            target_poss, verts_idx, self.n_verts, "verts_idx", envs_idx, (3,), batched_idx=True
        )
        if is_target_current:
            verts_pos = self._read_data(self.rod_state.verts.pos, envs_idx, None)
            target_poss = torch.gather(verts_pos, 1, verts_idx.clamp(min=0)[..., None].expand(-1, -1, 3))
        if link_idx >= 0:
            rigid_solver = self._sim.rigid_solver
            links_envs_idx = envs_idx if self.n_envs > 0 else None
            link_pos = rigid_solver.get_links_pos(links_idx=link_idx, envs_idx=links_envs_idx)
            link_quat = rigid_solver.get_links_quat(links_idx=link_idx, envs_idx=links_envs_idx)
            link_pos = broadcast_tensor(link_pos, gs.tc_float, (len(envs_idx), 1, 3))
            link_quat = broadcast_tensor(link_quat, gs.tc_float, (len(envs_idx), 1, 4))
            target_poss = gu.inv_transform_by_trans_quat(target_poss, link_pos, link_quat)
        kernel_set_rod_verts_constraints(
            verts_idx,
            envs_idx,
            link_idx,
            target_pos=target_poss.contiguous(),
            rod_state=self.rod_state,
            is_constrained=True,
        )

    @gs.assert_built
    @mutates()
    def remove_vertex_constraints(self, verts_idx=None, envs_idx=None):
        """Remove the constraints of some vertices of the rods (see 'set_vertex_constraints')."""
        target_poss, verts_idx, envs_idx = self._sanitize_io_variables(
            0.0, verts_idx, self.n_verts, "verts_idx", envs_idx, (3,), batched_idx=True
        )
        self._check_verts_freed(verts_idx, envs_idx, None)
        kernel_set_rod_verts_constraints(
            verts_idx, envs_idx, link_idx=-1, target_pos=target_poss, rod_state=self.rod_state, is_constrained=False
        )

    def get_verts_contact_geom_idx(self, verts_idx=None, envs_idx=None):
        """
        Get a rigid geom each vertex of the rods penetrated during the last step, -1 for none.

        It raises an exception in a scene where the rods collide with no rigid geom.

        A vertex penetrates a geom where its sphere overlaps it, or the capsule of one of its edges does at a point
        closer to it than to the other vertex of the edge. Each substep of the step in which a vertex penetrates some
        geom records the geom it penetrates deepest, so that the geom of the latest such substep is reported, also when
        the vertex left it before the end of the step. Fixed and constrained vertices, which do not collide with the
        rigid geoms, never penetrate any. Only the geoms that need coupling are considered.

        Parameters
        ----------
        verts_idx : None | int | array_like, shape (N,), optional
            Global index of the vertices. If None, all vertices will be considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to read. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        geom_idx : torch.Tensor, shape ([M,] N)
            The global index of the geom, in each environment.
        """
        array = self.rod_state.verts.contact_geom_idx
        # The array is a placeholder without the coupling of the rods with the rigid geoms (see 'unused' in Data)
        if not array.shape:
            gs.raise_exception("The contacts of the rods need the coupling of the rods with the rigid geoms.")
        tensor = self._read_data(array, envs_idx, verts_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_rods_energy(self, envs_idx=None):
        """
        Get the stretching, bending and twisting energies of each rod, in J, at the current state.

        The stretching energy of an inextensible rod takes its stiffness capped at the substep (see 'K' of the rod
        material), the energy of the force it applies.

        Returns
        -------
        energy : torch.Tensor, shape ([M,] n_rods, 3)
            The stretching, bending and twisting energy of each rod, in each environment.
        """
        kernel_compute_rod_forces(self.rod_state, self.rod_info, self.rod_config)
        stretching, bending, twisting = (
            qd_to_torch(array, envs_idx, transpose=True)
            for array in (
                self.rod_state.edges.stretching_energy,
                self.rod_state.hinges.bending_energy,
                self.rod_state.hinges.twisting_energy,
            )
        )
        energy = torch.zeros((stretching.shape[0], self.n_rods, 3), dtype=gs.tc_float, device=gs.device)
        energy[..., 0].index_add_(1, self._edges_rod_idx, stretching)
        energy[..., 1].index_add_(1, self._hinges_rod_idx, bending)
        energy[..., 2].index_add_(1, self._hinges_rod_idx, twisting)
        return energy[0] if self.n_envs == 0 else energy

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def is_active(self):
        """Whether the scene holds any rod."""
        return self.n_verts > 0

    @property
    def n_rods(self):
        """The number of rods of the scene."""
        return len(self._entities)

    @property
    def n_verts(self):
        """The number of vertices of all the rods."""
        return sum(entity.n_verts for entity in self._entities)

    @property
    def n_edges(self):
        """The number of edges of all the rods."""
        return sum(entity.n_edges for entity in self._entities)

    @property
    def n_hinges(self):
        """The number of hinges of all the rods, the vertices joining two edges."""
        return sum(entity.n_hinges for entity in self._entities)

    @property
    def n_edge_pairs(self):
        """The number of pairs of edges that can collide, those of a rod closer than the adjacent gap left out."""
        return self._n_edge_pairs

    @property
    def n_edge_pair_candidates(self):
        """The capacity of the candidate pairs of edges of the broadphase, per environment."""
        return self._n_edge_pair_candidates

    @property
    def has_broadphase(self):
        """Whether the pairs of edges tested for rod-rod contact come from a broadphase, the possible pairs exceeding
        the capacity set by the option 'multiplier_contact_candidates'."""
        return self._has_broadphase

    @property
    def n_bvh_leaves(self):
        """The number of leaves of the hierarchy of the broadphase, a power of two."""
        return self._n_bvh_leaves

    @property
    def bvh_depth(self):
        """The depth of the hierarchy of the broadphase."""
        return self._bvh_depth

    @property
    def contact_margin(self):
        """The margin of the search for rod-rod contacts, in meters (see 'RodOptions.contact_margin')."""
        return self._contact_margin


# ------------------------------------------------------------------------------------
# ------------------------------------ drawing ---------------------------------------
# ------------------------------------------------------------------------------------

# The number of vertices of each ring of the tube drawn around a rod, and the number of rings of each cap closing an
# open rod, its pole included
ROD_TUBE_N_RADIAL = 16
ROD_TUBE_N_CAP = 8
# The scale of the size of the markers of the constrained vertices relative to the largest radius of the rods, larger
# than the tube to stand out of it
CONSTRAINED_VERTEX_SIZE_SCALE = 1.5


class RodScopedRenderContext(ScopedRenderContext[RodSolver]):
    """The tube drawn around each rod, and the marker of its constrained vertices, as the visual options ask.

    The tube surrounds each vertex of the centerline with a ring at its radius, perpendicular to the mean tangent of its
    edges and turned by the first director of their reference frames, so that a texture turns with the bending of the
    rod. The twist angle of the material frames leaves it in place: a rod spinning about its axis keeps its texture
    still.
    Hemispherical caps close the ends of an open rod. The texture coordinates run around the tube and along its
    vertices. The tube is the surface the rod collides with, which the debug views draw too.
    """

    def build(self) -> None:
        solver = self.owner
        n_radial, n_cap = ROD_TUBE_N_RADIAL, ROD_TUBE_N_CAP
        # The vertices of the tubes of every rod form one array, which the rods draw through 'verts_idx' so that a
        # renderer reads it once: a ring per vertex of the centerlines, then the rings and the pole of each cap.
        n_cap_verts = (n_cap - 1) * n_radial + 1
        n_ring_verts = solver.n_verts * n_radial
        n_ends = 2 * sum(not entity.is_loop for entity in solver.entities)
        self._verts = torch.zeros(
            (solver.n_envs_, n_ring_verts + n_ends * n_cap_verts, 3), dtype=gs.tc_float, device=gs.device
        )
        # The edges before and after each vertex, the end vertices of an open rod taking their single edge for both
        verts_edge_prev, verts_edge_next = [], []
        edges_vert_start, edges_vert_end = [], []
        # The vertex at each end of the open rods, and the direction of its cap along the tangent
        ends_vert, ends_sign = [], []
        i_radial = np.arange(n_radial)
        shapes = []
        for entity in solver.entities:
            n_verts, n_edges, is_loop = entity.n_verts, entity.n_edges, entity.is_loop
            verts_local_idx, edges_local_idx = np.arange(n_verts), np.arange(n_edges)
            edges_vert_start.append(entity.v_start + edges_local_idx)
            edges_vert_end.append(entity.v_start + (edges_local_idx + 1) % n_verts)
            if is_loop:
                verts_edge_prev.append(entity.e_start + (verts_local_idx - 1) % n_edges)
                verts_edge_next.append(entity.e_start + verts_local_idx)
            else:
                verts_edge_prev.append(entity.e_start + np.maximum(verts_local_idx - 1, 0))
                verts_edge_next.append(entity.e_start + np.minimum(verts_local_idx, n_edges - 1))

            # Two triangles per quad between consecutive rings
            rings_idx = np.arange(n_verts if is_loop else n_verts - 1)[:, None]
            a = rings_idx * n_radial + i_radial
            b = rings_idx * n_radial + (i_radial + 1) % n_radial
            c = ((rings_idx + 1) % n_verts) * n_radial + i_radial
            d = ((rings_idx + 1) % n_verts) * n_radial + (i_radial + 1) % n_radial
            faces = [np.stack((a, b, c), -1).reshape((-1, 3)), np.stack((d, c, b), -1).reshape((-1, 3))]
            uvs = [np.stack(np.broadcast_arrays(i_radial / n_radial, verts_local_idx[:, None]), -1).reshape((-1, 2))]
            mesh_verts_idx = [entity.v_start * n_radial + np.arange(n_verts * n_radial)]
            if not is_loop:
                n_mesh_verts = n_verts * n_radial
                for i_end, sign in ((0, -1.0), (n_verts - 1, 1.0)):
                    mesh_verts_idx.append(n_ring_verts + len(ends_vert) * n_cap_verts + np.arange(n_cap_verts))
                    uvs.append(np.zeros((n_cap_verts, 2)))
                    ends_vert.append(entity.v_start + i_end)
                    ends_sign.append(sign)
                    # The rings of the cap, starting from the end ring of the tube, then the fan to the pole
                    rings_start = np.concatenate(([i_end * n_radial], n_mesh_verts + np.arange(n_cap - 1) * n_radial))
                    a = rings_start[:-1, None] + i_radial
                    b = rings_start[:-1, None] + (i_radial + 1) % n_radial
                    c = rings_start[1:, None] + i_radial
                    d = rings_start[1:, None] + (i_radial + 1) % n_radial
                    i_pole = n_mesh_verts + (n_cap - 1) * n_radial
                    fan = np.stack((rings_start[-1] + i_radial, rings_start[-1] + (i_radial + 1) % n_radial), -1)
                    # The winding is reversed at the start, so that the faces point outward at both ends
                    if sign > 0.0:
                        caps_faces = (np.stack((a, b, c), -1), np.stack((d, c, b), -1))
                    else:
                        caps_faces = (np.stack((a, c, b), -1), np.stack((d, b, c), -1))
                        fan = fan[:, ::-1]
                    faces += [cap_faces.reshape((-1, 3)) for cap_faces in caps_faces]
                    faces.append(np.concatenate((fan, np.full((n_radial, 1), i_pole)), -1))
                    n_mesh_verts = i_pole + 1
            shapes.append(
                DynamicMesh(
                    np.concatenate(faces),
                    entity.surface,
                    self._verts,
                    np.concatenate(uvs),
                    SegmentationKeys(entity.idx, entity.idx, entity.idx),
                    verts_idx=np.concatenate(mesh_verts_idx),
                )
            )
        self._shapes = tuple(shapes)
        self._verts_edge_prev, self._verts_edge_next, self._edges_vert_start, self._edges_vert_end = (
            torch.as_tensor(np.concatenate(verts_idx), dtype=gs.tc_int, device=gs.device)
            for verts_idx in (verts_edge_prev, verts_edge_next, edges_vert_start, edges_vert_end)
        )
        self._ends_vert = torch.tensor(ends_vert, dtype=gs.tc_int, device=gs.device)
        self._ends_sign = torch.tensor(ends_sign, dtype=gs.tc_float, device=gs.device)
        rings_angle = 2.0 * np.pi * i_radial / n_radial
        caps_angle = 0.5 * np.pi * np.arange(1, n_cap) / n_cap
        self._rings_cos, self._rings_sin, self._caps_cos, self._caps_sin = (
            torch.as_tensor(values, dtype=gs.tc_float, device=gs.device)
            for values in (np.cos(rings_angle), np.sin(rings_angle), np.cos(caps_angle), np.sin(caps_angle))
        )

        # The marker of the constrained vertices, drawn at every vertex and shown at those fixed or constrained
        self._constrained_verts: Points | None = None
        if solver.options.vis.constraints:
            radius = qd_to_torch(solver.rod_info.verts.radius).max().item()
            self._constrained_verts = Points(
                ArrayRef(solver.rod_state.verts.pos),
                radius=max(CONSTRAINT_POINT_RADIUS, CONSTRAINED_VERTEX_SIZE_SCALE * radius),
                color=CONSTRAINT_COLOR,
                is_active=torch.zeros((solver.n_envs_, solver.n_verts), dtype=gs.tc_bool, device=gs.device),
            )

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        """Compute the vertices of the tubes of every rod at once in the environments asked, and return the tubes."""
        if envs_idx is not None:
            solver = self.owner
            pos = qd_to_torch(solver.rod_state.verts.pos, envs_idx, transpose=True)
            d1 = qd_to_torch(solver.rod_state.edges.d1_ref, envs_idx, transpose=True)
            radius = qd_to_torch(solver.rod_info.verts.radius)
            edges = pos[:, self._edges_vert_end] - pos[:, self._edges_vert_start]
            tangents = edges / torch.linalg.norm(edges, dim=-1, keepdim=True)
            tangents_next = tangents[:, self._verts_edge_next]
            d1_next = d1[:, self._verts_edge_next]
            # The mean of two nearly opposite directions is undefined, so the direction of the next edge replaces it
            verts_tangent = tangents[:, self._verts_edge_prev] + tangents_next
            verts_tangent = torch.where(
                (verts_tangent**2).sum(dim=-1, keepdim=True) < 1.0, tangents_next, verts_tangent
            )
            verts_tangent = verts_tangent / torch.linalg.norm(verts_tangent, dim=-1, keepdim=True)
            verts_normal = d1[:, self._verts_edge_prev] + d1_next
            verts_normal = torch.where((verts_normal**2).sum(dim=-1, keepdim=True) < 1.0, d1_next, verts_normal)
            verts_normal = verts_normal - (verts_normal * verts_tangent).sum(dim=-1, keepdim=True) * verts_tangent
            verts_normal = verts_normal / torch.linalg.norm(verts_normal, dim=-1, keepdim=True)
            verts_binormal = torch.linalg.cross(verts_tangent, verts_normal, dim=-1)
            rings_dir = (
                self._rings_cos[:, None] * verts_normal[..., None, :]
                + self._rings_sin[:, None] * verts_binormal[..., None, :]
            )
            rings = pos[..., None, :] + radius[:, None, None] * rings_dir
            # The caps of the open rods, each a stack of rings shrinking toward the pole along the end tangent
            ends_pos = pos[:, self._ends_vert]
            ends_tangent = verts_tangent[:, self._ends_vert]
            ends_radius = radius[self._ends_vert]
            ends_offset = self._ends_sign * ends_radius
            caps_center = (
                ends_pos[:, :, None] + ends_offset[:, None, None] * self._caps_sin[:, None] * ends_tangent[:, :, None]
            )
            caps_rings = (
                caps_center[..., None, :]
                + ends_radius[:, None, None, None] * self._caps_cos[:, None, None] * rings_dir[:, self._ends_vert, None]
            )
            poles = ends_pos + ends_offset[:, None] * ends_tangent
            caps = torch.cat((caps_rings.flatten(2, 3), poles[:, :, None]), dim=2)
            self._verts[envs_idx] = torch.cat((rings.flatten(1, 2), caps.flatten(1, 2)), dim=1)
        return self._shapes

    def update_markers(self, envs_idx: torch.Tensor) -> tuple[Shape, ...]:
        if self._constrained_verts is None:
            return ()
        # The setters of the fixed and constrained vertices notify no change (an input of the next step, which the
        # rollout graph records as state, see 'mutates'), so the markers follow them once a step makes them stale
        solver = self.owner
        is_fixed = qd_to_torch(solver.rod_state.verts.is_fixed, envs_idx, transpose=True)
        is_constrained = qd_to_torch(solver.rod_state.verts.is_constrained, envs_idx, transpose=True)
        self._constrained_verts.is_active[envs_idx] = torch.logical_or(is_fixed, is_constrained)
        return (self._constrained_verts,)
