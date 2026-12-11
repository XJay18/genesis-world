from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidLink
from genesis.options.surfaces import Surface
from genesis.utils.misc import broadcast_tensor

from .base_entity import Entity

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.rod_solver import RodSolver


class RodEntity(Entity):
    """
    A rod: a discrete elastic rod made of a chain of vertices, open or closed into a loop.

    Each pair of consecutive vertices forms an edge carrying a material frame, which twists about it. Each vertex
    joining two edges is a hinge, where the rod bends and twists. The entity interfaces with the rod solver, which
    holds the state of every rod of the scene.

    Parameters
    ----------
    scene : Scene
        The simulation scene that this entity belongs to.
    solver : RodSolver
        The solver simulating the entity.
    surface : Surface
        The surface the rod is rendered with.
    idx : int
        Index of the entity within the scene.
    rod_idx : int
        Index of the rod within the solver.
    v_start, e_start, h_start : int
        Index of the first vertex, edge and hinge of the rod within the solver.
    spec : gs.entities.Rod
        The entity spec the rod is constructed from, whose morph gives its initial shape.
    """

    def __init__(
        self,
        scene: "Scene",
        solver: "RodSolver",
        surface: Surface,
        idx: int,
        rod_idx: int,
        v_start: int,
        e_start: int,
        h_start: int,
        spec: "gs.entities.Rod",
    ) -> None:
        super().__init__(idx, scene, solver, surface, spec)
        morph = spec.morph

        self._rod_idx = rod_idx
        self._v_start = v_start
        self._e_start = e_start
        self._h_start = h_start

        if isinstance(morph, gs.morphs.Rod):
            verts = np.load(morph.file) * np.array(morph.scale, dtype=gs.np_float)
            if verts.ndim != 2 or verts.shape[-1] != 3 or verts.shape[0] < 3:
                gs.raise_exception(f"Expected at least 3 vertices of shape (n_vertices, 3), got {verts.shape}.")
            self._is_loop = morph.is_loop
        else:
            axis = "xyz".index(morph.axis)
            if morph.type == "rod":
                verts = np.zeros((morph.n_vertices, 3), dtype=gs.np_float)
                verts[:, axis] = morph.interval * np.arange(morph.n_vertices)
            else:
                if morph.type == "circle":
                    angles = 2.0 * np.pi * np.arange(morph.n_vertices) / (morph.n_vertices + morph.gap)
                else:
                    n_slots = morph.n_vertices + 2 * morph.gap
                    angles = np.pi * np.arange(morph.gap, morph.gap + morph.n_vertices) / (n_slots - 1)
                verts = np.zeros((morph.n_vertices, 3), dtype=gs.np_float)
                verts[:, axis] = morph.radius * np.cos(angles)
                verts[:, (axis + 1) % 3] = morph.radius * np.sin(angles)
            self._is_loop = morph.is_loop
        verts = verts + np.array(morph.pos, dtype=gs.np_float)

        # The orientation of the morph, composed with its offset, rotates the vertices about their center, then the
        # offset position translates them in the frame of the morph
        morph_quat = np.array(morph.quat, dtype=gs.np_float)
        init_quat = gu.transform_quat_by_quat(np.array(morph.offset_quat, dtype=gs.np_float), morph_quat)
        verts_COM = verts.mean(axis=0)
        init_positions = (verts - verts_COM) @ gu.quat_to_R(init_quat).T + verts_COM
        offset_shift = gu.transform_by_quat(np.array(morph.offset_pos, dtype=gs.np_float), morph_quat)
        init_positions = init_positions + offset_shift
        self.init_positions = torch.tensor(init_positions, dtype=gs.tc_float, device=gs.device)
        self.init_positions_COM_offset = torch.tensor(
            init_positions - (verts_COM + offset_shift), dtype=gs.tc_float, device=gs.device
        )
        if not isinstance(morph.fixed, bool) and not all(-self.n_verts <= i_v < self.n_verts for i_v in morph.fixed):
            gs.raise_exception(
                f"Expected fixed vertex indices in [-{self.n_verts}, {self.n_verts}) for a rod of {self.n_verts} "
                f"vertices, got {morph.fixed}."
            )
        if morph.rest_length is not None and spec.material.inextensible:
            gs.raise_exception(
                "The projections of an inextensible rod would snap each of its edges to its rest length in the first "
                "substep. Set 'inextensible=False' on its material to give it a 'rest_length'."
            )

    @gs.assert_unbuilt
    def _build(self) -> None:
        self._is_built = True

    # ------------------------------------------------------------------------------------
    # ----------------------------------- basic entity ops -------------------------------
    # ------------------------------------------------------------------------------------

    def set_position(self, pos, envs_idx=None):
        """
        Set the position of every vertex of the rod, or place the rod in its initial shape around a given center.

        A value whose next-to-last dimension has one entry per vertex, shape ([M,] n_verts, 3), sets every vertex, also
        when the number of environments equals the number of vertices. Any other value, shape (3,), (M, 3) or (M, 1, 3),
        is the mean position of the vertices, around which they take their initial positions, (M, 1, 3) being
        unambiguous whatever the number of vertices. The twist of the edges is kept (see 'set_verts_pos').

        Parameters
        ----------
        pos : array_like, shape ([M,] [n_verts | 1,] 3)
            The positions of the vertices, or their mean position, in meters.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        shape = np.shape(pos)
        if len(shape) < 2 or shape[-2] != self.n_verts:
            center_shape = (*shape[:-1], 1, 3) if len(shape) < 3 else shape
            pos = self.init_positions_COM_offset + broadcast_tensor(pos, gs.tc_float, center_shape)
        self.set_verts_pos(pos, envs_idx=envs_idx)

    def set_velocity(self, vel, envs_idx=None):
        """
        Set the velocity of every vertex of the rod, or one velocity shared by all of them.

        The shape of the value is read as in 'set_position': shape ([M,] n_verts, 3) sets every vertex, shape (3,),
        (M, 3) or (M, 1, 3) is shared by the vertices. A fixed vertex gets zero velocity and a constrained one, fixed or
        not, keeps its own (see 'RodSolver.set_verts_vel').

        Parameters
        ----------
        vel : array_like, shape ([M,] [n_verts | 1,] 3)
            The velocities of the vertices, or the one they share, in m/s.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        shape = np.shape(vel)
        if len(shape) < 2 or shape[-2] != self.n_verts:
            vel = broadcast_tensor(vel, gs.tc_float, (*shape[:-1], 1, 3) if len(shape) < 3 else shape)
        self.set_verts_vel(vel, envs_idx=envs_idx)

    # ------------------------------------------------------------------------------------
    # ---------------------------- interfacing with solver -------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def set_verts_pos(self, poss, verts_idx_local=None, envs_idx=None):
        """
        Set the position of some vertices.

        The reference frames of the edges follow their new directions, so that the twist of the rod is kept. The scene
        chose at build whether the bending is projected (see 'E' of the material), which holds while the edges stay
        longer than about 0.75 times their rest or initial lengths, the shorter: positions compressing the rod further
        can make its explicit bending unstable.

        Parameters
        ----------
        poss : array_like, shape ([M,] [N,] 3)
            The position of each vertex, in meters.
        verts_idx_local : None | int | array_like, shape ([M,] N)
            Index of the vertices relative to this entity, once for every environment or one row per environment. If
            None, all vertices will be considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True, batched_idx=True)
        self._solver.set_verts_pos(poss, verts_idx, envs_idx)

    @gs.assert_built
    def set_verts_vel(self, vels, verts_idx_local=None, envs_idx=None):
        """
        Set the velocity of some vertices, in m/s (see 'set_verts_pos' for the arguments).

        A fixed vertex gets zero velocity and a constrained one, fixed or not, keeps its own (see
        'RodSolver.set_verts_vel').
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True, batched_idx=True)
        self._solver.set_verts_vel(vels, verts_idx, envs_idx)

    @gs.assert_built
    def get_verts_pos(self, verts_idx_local=None, envs_idx=None):
        """
        Get the position of some vertices.

        Parameters
        ----------
        verts_idx_local : None | int | array_like, shape (N,)
            Index of the vertices relative to this entity, the same in every environment. If None, all vertices will be
            considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to get. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        poss : torch.Tensor, shape ([M,] N, 3)
            The position of each vertex, in meters.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True)
        return self._solver.get_verts_pos(verts_idx, envs_idx)

    @gs.assert_built
    def get_verts_vel(self, verts_idx_local=None, envs_idx=None):
        """
        Get the velocity of some vertices (see 'get_verts_pos').

        Returns
        -------
        vels : torch.Tensor, shape ([M,] N, 3)
            The velocity of each vertex, in m/s.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True)
        return self._solver.get_verts_vel(verts_idx, envs_idx)

    @gs.assert_built
    def get_verts_substep_vel(self, verts_idx_local=None, envs_idx=None):
        """
        Get the velocity at which some vertices moved over the last substep: their displacement over it divided by its
        duration (see 'get_verts_pos').

        It differs from 'get_verts_vel' where a rigid geom holds a vertex that the rest of the rod presses into it at
        every substep, the vertex keeping the velocity of the press while it stays in place. See
        'RodSolver.get_verts_substep_vel'.

        Returns
        -------
        vels : torch.Tensor, shape ([M,] N, 3)
            The velocity of each vertex over the last substep, in m/s.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True)
        return self._solver.get_verts_substep_vel(verts_idx, envs_idx)

    @gs.assert_built
    def set_edges_theta(self, theta, edges_idx_local=None, envs_idx=None):
        """
        Set the twist angle of the material frame of some edges about their tangent, in radians.

        The rod twists at each vertex by the difference of the angles of its two edges (on top of the turn of the frames
        the angles are measured from), taken within half a turn of its rest twist: a difference set past pi reads as the
        twist the other way, 2 pi less. Half a turn per edge is far beyond the twist of any rope (628 rad/m at 5 mm
        edges), so that only angles set with whole turns between neighbouring edges meet it.

        Parameters
        ----------
        theta : float | array_like, shape ([M,] [N,])
            The twist angle of each edge.
        edges_idx_local : None | int | array_like, shape ([M,] N), optional
            Index of the edges relative to this entity, once for every environment or one row per environment. If None,
            all edges will be considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        edges_idx = self._get_global_idx(edges_idx_local, self.n_edges, self._e_start, unsafe=True, batched_idx=True)
        self._solver.set_edges_theta(theta, edges_idx, envs_idx)

    @gs.assert_built
    def get_edges_theta(self, edges_idx_local=None, envs_idx=None):
        """
        Get the twist angle of the material frame of some edges about their tangent, in radians.

        Parameters
        ----------
        edges_idx_local : None | int | array_like, shape (N,)
            Index of the edges relative to this entity, the same in every environment. If None, all edges will be
            considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to get. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        theta : torch.Tensor, shape ([M,] N)
            The twist angle of each edge.
        """
        edges_idx = self._get_global_idx(edges_idx_local, self.n_edges, self._e_start, unsafe=True)
        return self._solver.get_edges_theta(edges_idx, envs_idx)

    @gs.assert_built
    def set_stretching_stiffness(self, stiffness, envs_idx=None):
        """Set the stretching stiffness of the rod in some environments, in Pa (see 'RodSolver.set_rods_stiffness')."""
        self._solver.set_rods_stiffness(stiffness, self._rod_idx, envs_idx, kind=0)

    @gs.assert_built
    def set_bending_stiffness(self, stiffness, envs_idx=None):
        """Set the bending stiffness of the rod in some environments, in Pa (see 'RodSolver.set_rods_stiffness')."""
        self._solver.set_rods_stiffness(stiffness, self._rod_idx, envs_idx, kind=1)

    @gs.assert_built
    def set_twisting_stiffness(self, stiffness, envs_idx=None):
        """Set the twisting stiffness of the rod in some environments, in Pa (see 'RodSolver.set_rods_stiffness')."""
        self._solver.set_rods_stiffness(stiffness, self._rod_idx, envs_idx, kind=2)

    @gs.assert_built
    def set_stretching_damping(self, damping, envs_idx=None):
        """Set the stretching damping of the rod in some environments, in Pa s (see 'RodSolver.set_rods_stiffness')."""
        self._solver.set_rods_stiffness(damping, self._rod_idx, envs_idx, kind=3)

    @gs.assert_built
    def get_stretching_stiffness(self, envs_idx=None):
        """
        Get the stretching stiffness of the rod in some environments, in Pa.

        Returns
        -------
        stiffness : torch.Tensor, shape ([M,])
            The stiffness in each environment.
        """
        return self._solver.get_rods_stiffness(self._rod_idx, envs_idx, kind=0)[..., 0]

    @gs.assert_built
    def get_bending_stiffness(self, envs_idx=None):
        """Get the bending stiffness of the rod in some environments, in Pa (see 'get_stretching_stiffness')."""
        return self._solver.get_rods_stiffness(self._rod_idx, envs_idx, kind=1)[..., 0]

    @gs.assert_built
    def get_twisting_stiffness(self, envs_idx=None):
        """Get the twisting stiffness of the rod in some environments, in Pa (see 'get_stretching_stiffness')."""
        return self._solver.get_rods_stiffness(self._rod_idx, envs_idx, kind=2)[..., 0]

    @gs.assert_built
    def get_stretching_damping(self, envs_idx=None):
        """Get the stretching damping of the rod in some environments, in Pa s (see 'get_stretching_stiffness')."""
        return self._solver.get_rods_stiffness(self._rod_idx, envs_idx, kind=3)[..., 0]

    @gs.assert_built
    def set_verts_fixed(self, fixed, verts_idx_local=None, envs_idx=None):
        """
        Set whether some vertices are fixed, keeping their position at zero velocity.

        Fixing a vertex that is not constrained sets its velocity to zero. This is part of the state (see
        'RodSolver.set_verts_fixed'). Freeing a vertex raises an error where the scene bends explicitly and the freed
        vertex would make the bending of its rod unstable at the substep (see 'E' in the rod material): build the scene
        with it free, or take a shorter substep.

        Parameters
        ----------
        fixed : bool | array_like, shape ([M,] [N,])
            Whether each vertex is fixed.
        verts_idx_local : None | int | array_like, shape ([M,] N)
            Index of the vertices relative to this entity (see 'set_verts_pos').
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True, batched_idx=True)
        self._solver.set_verts_fixed(fixed, verts_idx, envs_idx)

    @gs.assert_built
    def get_verts_kinematic(self, verts_idx_local=None, envs_idx=None):
        """
        Get whether some vertices move kinematically, fixed or constrained to a target.

        Parameters
        ----------
        verts_idx_local : None | int | array_like, shape ([M,] N)
            Index of the vertices relative to this entity (see 'set_verts_pos').
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to read. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        is_kinematic : torch.Tensor, shape ([M,] N)
            Whether each vertex is fixed or constrained, in each environment.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True, batched_idx=True)
        return self._solver.get_verts_kinematic(verts_idx, envs_idx)

    @gs.assert_built
    def set_vertex_constraints(self, verts_idx_local, target_poss=None, link=None, envs_idx=None):
        """
        Constrain some vertices to target positions, or to follow a rigid link.

        A constrained vertex moves with its target from the next substep on, at the velocity of the link at the target
        where it follows one. This is part of the state, which a differentiable rollout may change between two steps
        (see 'RodSolver.set_vertex_constraints' for the velocity of a vertex released).

        Parameters
        ----------
        verts_idx_local : None | int | array_like, shape ([M,] N)
            Index of the vertices relative to this entity (see 'set_verts_pos').
        target_poss : None | array_like, shape ([M,] [N,] 3), optional
            Target position of each vertex in the world frame, in meters. If None, the current positions are used.
            Defaults to None.
        link : RigidLink, optional
            The rigid link the vertices follow, keeping the offset of their targets to the link at the time of the call.
            If None, the targets stay in place. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        if link is not None and not isinstance(link, RigidLink):
            gs.raise_exception("Only RigidLink is supported for vertex constraints.")
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True, batched_idx=True)
        link_idx = -1 if link is None else link.idx
        self._solver.set_vertex_constraints(verts_idx, target_poss, link_idx, envs_idx)

    @gs.assert_built
    def remove_vertex_constraints(self, verts_idx_local=None, envs_idx=None):
        """Remove the constraints of some vertices (see 'set_vertex_constraints'), of all of them if None.

        This raises an error where a vertex left free would make the explicit bending of its rod unstable at the
        substep, as freeing it does (see 'set_verts_fixed').
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True, batched_idx=True)
        self._solver.remove_vertex_constraints(verts_idx, envs_idx)

    @gs.assert_built
    def get_verts_contact_geom_idx(self, verts_idx_local=None, envs_idx=None):
        """
        Get a rigid geom each vertex penetrated during the last step, -1 for none.

        See 'RodSolver.get_verts_contact_geom_idx' for the geom reported. It raises an exception in a scene where the
        rods collide with no rigid geom.

        Parameters
        ----------
        verts_idx_local : None | int | array_like, shape (N,)
            Index of the vertices relative to this entity. If None, all vertices will be considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to read. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        geom_idx : torch.Tensor, shape ([M,] N)
            The global index of the geom, in each environment.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_verts, self._v_start, unsafe=True)
        return self._solver.get_verts_contact_geom_idx(verts_idx, envs_idx)

    @gs.assert_built
    def get_geodesic_distance(self, verts_idx_start, verts_idx_end, envs_idx=None):
        """
        Get the length of the rod between two of its vertices, the sum of the current lengths of the edges joining them.

        The path runs along the vertices of increasing index. The length follows the positions of a differentiable
        rollout, so that a loss reading it carries its gradient.

        Parameters
        ----------
        verts_idx_start : int
            Index of the first vertex, relative to this entity.
        verts_idx_end : int
            Index of the last vertex, relative to this entity, greater than the first. The number of vertices of a
            loop reaches the first vertex again.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to read. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        distance : torch.Tensor, shape ([M,])
            The length of the rod between the two vertices, in m, in each environment.
        """
        if not 0 <= verts_idx_start < verts_idx_end <= self.n_edges:
            gs.raise_exception(
                f"Expected vertex indices 0 <= start < end <= {self.n_edges}, got {verts_idx_start} and "
                f"{verts_idx_end}."
            )
        verts_idx = [self._v_start + i_v % self.n_verts for i_v in range(verts_idx_start, verts_idx_end + 1)]
        verts_pos = self._solver.get_verts_pos(verts_idx, envs_idx)
        return torch.linalg.norm(verts_pos[..., 1:, :] - verts_pos[..., :-1, :], dim=-1).sum(dim=-1)

    @gs.assert_built
    def get_total_length(self, envs_idx=None):
        """
        Get the current length of the rod, the sum of the current lengths of its edges, closing edge of a loop included.

        Returns
        -------
        length : torch.Tensor, shape ([M,])
            The length of the rod, in m, in each environment (see 'get_geodesic_distance').
        """
        return self.get_geodesic_distance(verts_idx_start=0, verts_idx_end=self.n_edges, envs_idx=envs_idx)

    @gs.assert_built
    def get_energy(self, envs_idx=None):
        """
        Get the stretching, bending and twisting energies of the rod at its current state, in J.

        Returns
        -------
        energy : torch.Tensor, shape ([M,] 3)
            The stretching, bending and twisting energy, in each environment.
        """
        return self._solver.get_rods_energy(envs_idx)[..., self._rod_idx, :]

    # ------------------------------------------------------------------------------------
    # --------------------------------- naming methods -----------------------------------
    # ------------------------------------------------------------------------------------

    def _get_morph_identifier(self) -> str:
        if isinstance(self._morph, gs.morphs.Rod):
            return f"rod_{Path(self._morph.file).stem}"
        return f"rod_{self._morph.type}"

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def n_verts(self):
        """Number of vertices of the rod."""
        return len(self.init_positions)

    @property
    def n_edges(self):
        """Number of edges of the rod."""
        return self.n_verts if self._is_loop else self.n_verts - 1

    @property
    def n_hinges(self):
        """Number of hinges of the rod, the vertices joining two of its edges."""
        return self.n_verts if self._is_loop else self.n_verts - 2

    @property
    def init_edges_length(self):
        """The lengths of the edges of the rod in its initial shape, in m, the closing edge of a loop included."""
        edges = torch.roll(self.init_positions, -1, dims=0)[: self.n_edges] - self.init_positions[: self.n_edges]
        return torch.linalg.norm(edges, dim=-1)

    @property
    def rest_length(self):
        """The length the rod relaxes to, in m: the 'rest_length' of its morph if set, else its initial length."""
        if self._morph.rest_length is not None:
            return self._morph.rest_length
        return self.init_edges_length.sum().item()

    @property
    def is_loop(self):
        """Whether the last vertex of the rod connects back to the first one."""
        return self._is_loop

    @property
    def rod_idx(self):
        """Index of the rod within the solver."""
        return self._rod_idx

    @property
    def v_start(self):
        """Index of the first vertex of the rod within the solver."""
        return self._v_start

    @property
    def e_start(self):
        """Index of the first edge of the rod within the solver."""
        return self._e_start

    @property
    def h_start(self):
        """Index of the first hinge of the rod within the solver."""
        return self._h_start
