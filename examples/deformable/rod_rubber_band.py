import argparse
import math
import os

import genesis as gs
from genesis.utils.misc import tensor_to_array


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show visualization GUI")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, logging_level="warning")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1 / 300,
            # The pencils hold the stretched band at a substep of a fraction of a millisecond thanks to their friction,
            # a margin a frictionless wrap would lack (see 'RodMixin.rest_length')
            substeps=15,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -0.25, 0.15),
            camera_lookat=(0.0, 0.0, 0.03),
        ),
        show_viewer=args.vis,
    )

    plane = scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    # Three pencils of 7 mm and 4.5 g lying together along x just above the ground. The hand holds the top one, which
    # gravity spares, and the band holds the two others.
    pencil_radius, pencil_height = 0.0035, 0.175
    bundle_center = (0.0, 0.0, 0.011)
    pencils = [
        scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=pencil_radius,
                height=pencil_height,
                pos=(
                    bundle_center[0],
                    bundle_center[1] + 2.0 * pencil_radius / math.sqrt(3.0) * math.cos(angle),
                    bundle_center[2] + 2.0 * pencil_radius / math.sqrt(3.0) * math.sin(angle),
                ),
                euler=(0.0, 90.0, 0.0),
            ),
            material=gs.materials.Rigid(
                rho=4.5e-3 / (math.pi * pencil_radius**2 * pencil_height),
                friction=0.4,
                coup_friction=0.9,
                gravity_compensation=1.0 if i_p == 0 else 0.0,
            ),
        )
        for i_p, angle in enumerate(math.pi / 2.0 + 2.0 * math.pi / 3.0 * i for i in range(3))
    ]
    # A rubber band of 0.9 mm radius and 2.8 g/m, 2.5 cm long at rest, put around the bundle stretched to twice that
    # length. It starts as a circle around the bundle and pulls itself tight onto it. Its rest edges are long enough for
    # its bending stiffness at this substep (see 'RodMixin.rest_length').
    band_radius, band_rest_length = 0.0009, 0.025
    band = scene.add_entity(
        morph=gs.morphs.ParameterizedRod(
            type="circle",
            n_vertices=12,
            radius=2.0 * pencil_radius / math.sqrt(3.0) + pencil_radius + band_radius + 0.0005,
            axis="y",
            pos=bundle_center,
            rest_length=band_rest_length,
        ),
        material=gs.materials.Rod.Base(
            K=7.8e5,
            E=2e5,
            G=1.1e5,
            inextensible=False,
            linear_density=2.8e-3,
            segment_radius=band_radius,
        ),
    )
    scene.build()
    # The hand drives the velocity of the held pencil
    pencils[0].set_dofs_kv([50.0, 50.0, 50.0, 0.05, 0.05, 0.05])

    # The band settles around the held bundle, then the hand lifts it at 10 cm/s and holds it
    n_steps_settle, n_steps_lift, n_steps_hold = (10, 10, 10) if "PYTEST_VERSION" in os.environ else (90, 150, 60)
    pencils_z_init = [tensor_to_array(pencil.get_pos())[2] for pencil in pencils]
    for i_s in range(n_steps_settle + n_steps_lift + n_steps_hold):
        velocity_z = 0.1 if n_steps_settle <= i_s < n_steps_settle + n_steps_lift else 0.0
        pencils[0].control_dofs_velocity([0.0, 0.0, velocity_z, 0.0, 0.0, 0.0])
        scene.step()
    pencils_rise = ", ".join(
        f"{1e3 * (tensor_to_array(p.get_pos())[2] - z):.1f} mm" for z, p in zip(pencils_z_init, pencils)
    )
    strain = tensor_to_array(band.get_total_length()) / band_rest_length - 1.0
    print(f"band strain: {strain:.3f}, rise of the pencils: {pencils_rise}")


if __name__ == "__main__":
    main()
