import math
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field, StrictBool

import genesis as gs
from genesis.constants import STRUCTURE
from genesis.typing import NonNegativeFloat, PositiveFloat

from ..base import Material

if TYPE_CHECKING:
    from genesis.engine.entities.rod_entity import RodEntity


class Base(Material["RodEntity"]):
    """
    The material of a rod: a discrete elastic rod resisting stretching, bending and twisting.

    Parameters
    ----------
    K : float, optional
        Stretching stiffness, the Young's modulus of the rod in tension, in Pa. An extensible rod stretches by its
        tension over K pi r^2, r being its radius, which the projections of each substep resolve: it stays stable at any
        substep, but a stiff rod at a long substep needs more projections to reach its stiffness (see
        'RodOptions.n_pbd_iters') and acts softer otherwise. Zero lets an extensible rod stretch freely. On an
        inextensible rod, the stiffness pulls back the drift of length its projections leave, through a force that stays
        stable at any substep: its stiffness K pi r^2 / l is capped at m / (4 dt^2), with l the rest length of the edge,
        m the lighter mass of its two vertices and dt the substep. A stiff light rod at a long substep thus pulls its
        drift back more slowly than its K asks, and a shorter substep raises the cap. Past the cap, the motion does not
        depend on K, whose gradient is zero, and the stretching energy of the rod (see 'RodEntity.get_energy') takes the
        capped stiffness, so that it depends on the substep. Default is 0.
    stretching_damping : float, optional
        Stretching damping, the viscosity of an extensible rod in tension, in Pa s: the rod resists the rate of its
        strain with a stress of this value times that rate, on top of the stress K times its strain. It damps the
        oscillations of the length of the rod, an edge between two vertices of mass m and rest length l ringing down at
        the rate stretching_damping * pi r^2 / (m l), the faster ones first, and the vibrations of a knot held under
        tension with them. The cost is a slower stretch: the rod creeps to the stretch of a new load over about
        stretching_damping / K seconds. Zero keeps the stretching elastic. It leaves an inextensible rod unchanged.
        Default is 0.
    E : float, optional
        Bending stiffness, the Young's modulus of the rod in bending, in Pa. Zero disables bending. A force integrated
        explicitly bends the rod while E < m l^2 L / (pi r^4 dt^2) about, with m the mass of a vertex, l the length of
        the shorter of its two edges, L the rest length of the hinge between them (the mean of their rest lengths), r
        the radius of the rod and dt the substep. The edges are taken at the shorter of their rest length, scaled by the
        'rest_length' of the morph where it is set, and their initial length, as for a rod placed compressed, the
        explicit force dividing by their current lengths. Where a rod of the scene is stiffer than 0.56 times that
        value, three quarters of the substep it allows, the projections of each substep resolve the bending of every rod
        of the scene instead, as a compliant constraint before the stretching that turns the edges with the rods. Their
        bending is then stable at any substep, their twisting keeping its own limit (see 'G'). The rods settle at their
        bend, but a few projections leave them softer than their material and stretch an inextensible rod, the more so
        the longer the substep: more projections or a shorter substep bring them closer (see 'n_pbd_iters'). The
        projections also damp the bending motion, which rings less than at a short substep, and a scene projecting the
        bending compiles longer and steps slower. The scene chooses at build from the stiffness of its materials and the
        vertices its morphs fix, so that a stiffer material, or a vertex freed, that the explicit bending would not
        integrate stably afterwards raises an error. The choice holds while the edges stay longer than about 0.75 times
        the lengths it takes them at, the margin of that 0.56: a rod compressed further during the run, such as a
        stretched soft rod springing back, a rod set or reset to a compressed state (see 'set_verts_pos' of the rod), or
        a soft rod squeezed by constraints or contacts, can bend unstably. At a given linear density, halving the edges
        takes a substep four times shorter to keep the bending explicit. Default is 1e6.
    G : float, optional
        Twisting stiffness, the shear modulus of the rod, in Pa, about the twist the rod is built with: an open rod is
        at rest untwisted, a loop at the twist its shape imposes on it, so that every rod starts at rest. The twist at
        each vertex counts within half a turn of its rest twist (see 'RodEntity.set_edges_theta'). Zero disables
        twisting. The twisting is integrated explicitly at any substep: its forces on the vertices stay stable while G
        |tw| < 2 m l^3 / (pi r^4 dt^2) about, with |tw| the twist of a hinge away from its rest twist in radians, m the
        mass of a vertex, l the length of its edges, r the radius of the rod and dt the substep, so that a twisted rod
        of stiff twist takes a short substep, whether or not the projections resolve its bending (see 'E'). Default is
        1e6.
    plastic_yield : float, optional
        Curvature beyond which bending deforms the rest shape permanently, in 1/m: the bend of the rod away from its
        rest shape, measured at each vertex as the length 2 tan(phi / 2) of the curvature binormal, phi being the
        turning angle there, over the rest length around the vertex (the mean rest length of its two edges). A finite
        yield lets the rod keep the shape it is bent into, as a wire does, at the cost of a rest shape that drifts with
        every sharp bend. Infinity keeps the rod elastic. Default is infinity.
    plastic_creep : float, optional
        How fast the rest shape follows a bend beyond the yield. At each substep, the rest curvature at a vertex bent
        beyond the yield moves toward its curvature by this value times the fraction 1 - (yield / bend)^2 of their
        difference. A value of 1 at most keeps the rest curvature between its previous value and the curvature. A
        smaller value spreads the plastic flow over more substeps, so that the rod holds a quick bend more elastically.
        Default is 1.
    static_friction : float, optional
        Static friction coefficient of the contacts between rods, a pair of edges in contact taking the mean of the
        coefficients of its four vertices. The contacts with rigid geoms take the friction of the geom instead
        ('coup_friction' of its material). Default is 0.3.
    kinetic_friction : float, optional
        Kinetic friction coefficient of the contacts between rods, averaged as 'static_friction'. Default is 0.25.
    restitution : float, optional
        Coefficient of restitution of the collisions of the rod with MPM materials, from 0 (the normal velocities
        equalize) to 1 (they bounce back elastically). Default is 0.
    mpm_friction : float, optional
        Friction coefficient of the contacts of the rod with MPM materials, which bounds the tangential impulse of a
        contact by this coefficient times its normal impulse. Zero lets the rod slide freely, so that a rod lying on a
        slope of soft material slides down it. A high value holds the rod in place but also drags the material along
        with it. Default is 0.3.
    inextensible : bool, optional
        Whether the edges keep their rest length through a projection every substep, at the cost of a small drift of the
        length the projection leaves, which the stiffness K pulls back up to its cap (see K). An inextensible rod held
        beyond its length, as a knot whose ends are pulled apart, has no stretch to give and presses its contacts into
        each other instead, whereas an extensible rod takes the load through the stretch its stiffness K sets. Default
        is True.
    segment_mass : float, optional
        Mass of each vertex, in kg, whatever the length of its edges: the mass of the rod grows with its number of
        vertices. Default is 0.02.
    linear_density : float or None, optional
        Mass per unit length of the rod, in kg/m, which gives each vertex the mass of half of each of its edges at
        their rest length: the rod weighs its linear density times its length, whatever its number of vertices. None
        gives every vertex the mass 'segment_mass', which cannot be set with it. Default is None.
    segment_radius : float, optional
        Radius of the rod, in m: the radius of the capsules its edges collide with and of the tube it is drawn as. The
        stiffnesses act through the cross-section of the rod, its area pi r^2 in stretching, its second moment of area
        pi r^4 / 4 in bending and its polar moment pi r^4 / 2 in twisting, so that a thicker rod is stiffer at the same
        moduli. Default is 0.01.
    twist_inertia : float or None, optional
        Rotational inertia of each edge about its tangent, in kg m^2, which sets how fast the twist follows its energy
        and how much angular momentum the spin of the edges holds. None takes the inertia of a solid cylinder of the
        mass of the edge (the mean of its two vertex masses) and the radius of the rod, m r^2 / 2. A larger value slows
        the twist, which then lags the bending and takes angular momentum from the vertices, so that a spinning rod
        slows down. Where the substep is too long to integrate the twist stably at this inertia, as for the stiff twist
        of short edges at the default 10 ms step, the inertia is raised to the smallest stable value: a shorter substep
        keeps it physical. The raise counts the twisting stiffness alone: the bending adds a twist stiffness only
        through a rest curvature, which stays stable while kb * kappa_rest < 8 m l / (pi E r^2 dt^2) at every vertex,
        with kb the length of the curvature binormal (2 tan(phi / 2) for a turning angle phi), kappa_rest the length of
        the rest curvature, m the mass of the edge, l its length and dt the substep, or at any substep where the
        projections resolve the bending (see 'E'), which turn the edges at the same inertia. Default is None.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.DEFORMABLE

    K: NonNegativeFloat = 0.0
    stretching_damping: NonNegativeFloat = 0.0
    E: NonNegativeFloat = 1.0e6
    G: NonNegativeFloat = 1.0e6
    plastic_yield: float = Field(default=math.inf, ge=0.0, allow_inf_nan=True)
    plastic_creep: NonNegativeFloat = 1.0
    static_friction: NonNegativeFloat = 0.3
    kinetic_friction: NonNegativeFloat = 0.25
    restitution: float = Field(default=0.0, ge=0.0, le=1.0)
    mpm_friction: NonNegativeFloat = 0.3
    inextensible: StrictBool = True
    segment_mass: PositiveFloat = 0.02
    linear_density: PositiveFloat | None = None
    segment_radius: PositiveFloat = 0.01
    twist_inertia: PositiveFloat | None = None

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.linear_density is not None and "segment_mass" in self.model_fields_set:
            gs.raise_exception("A rod material takes 'segment_mass' or 'linear_density', not both.")
