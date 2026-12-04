"""Plot raw demonstration XYZ trajectories: python student/plot_demonstrations.py."""

from pathlib import Path
import argparse
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rbylearn.learning.data import load_dataset  # noqa: E402


def mujoco_scene(dataset, episodes, trajectories, demo):
    """Build a static scene at one demo's start; trajectories remain in world space."""
    import mujoco
    from rbylearn.sim.launcher import make_simulation
    from rbylearn.sim.gripper import STROKE, place_object

    scene = json.loads((dataset / "dataset_config.json").read_text())["scene"]
    sim, robot, _, _, gripper = make_simulation(scene=ROOT / scene)
    episode = episodes[demo]
    q = sim.q()
    for chain, indices in (("torso", robot.torso_idx), ("left.arm", robot.left_arm_idx),
                           ("right.arm", robot.right_arm_idx)):
        q[list(indices)] = episode[f"{chain}.joints.position"][0]
    sim.data.qpos[sim.qpos_adr] = q
    mujoco.mj_forward(sim.model, sim.data)
    gripper.grasp_in_hand()
    for arm in ("left", "right"):
        closing = float(episode[f"{arm}.gripper.closing"][0, 0])
        sim.data.qpos[gripper.qpos[arm]] = [-(1 - closing) * STROKE, (1 - closing) * STROKE]
    for name in ("rod", "container"):
        # Attached objects follow the recorded hand pose; only free objects can be placed.
        if sim.model.body(name).jntnum[0] > 0:
            place_object(sim, name, episode[f"{name}.pose"][0])
    mujoco.mj_forward(sim.model, sim.data)
    base = sim.data.body("base")
    world_paths = [xyz @ base.xmat.reshape(3, 3).T + base.xpos for xyz in trajectories]
    return sim, world_paths


def add_trajectories(scene, trajectories):
    """Add nonphysical black line segments, within the viewer geometry budget."""
    import mujoco

    scene.ngeom = 0
    budget = scene.maxgeom // len(trajectories)
    if budget < 1:
        raise ValueError("Too many trajectories for the viewer geometry budget")
    for xyz in trajectories:
        indices = np.unique(np.linspace(0, len(xyz) - 1, min(len(xyz), budget + 1)).astype(int))
        for start, end in zip(xyz[indices[:-1]], xyz[indices[1:]]):
            if np.linalg.norm(end - start) < 1e-10:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                               np.zeros(3), np.eye(3).ravel(), np.array([1, 0.4, 0.8, 1.])) #Here's the color
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2., start, end)
            scene.ngeom += 1


def show_mujoco(dataset, episodes, trajectories, demo):
    import mujoco.viewer

    sim, paths = mujoco_scene(dataset, episodes, trajectories, demo)
    print(f"Showing all {len(paths)} trajectories; robot and objects at demo {demo}'s start. Close window to exit.")
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = np.concatenate(paths).mean(axis=0)
            viewer.cam.distance = 1.5
            viewer.cam.azimuth = 170
            viewer.cam.elevation = -30
            viewer.opt.geomgroup[3] = 0
            add_trajectories(viewer.user_scn, paths)
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature", choices=["left.ee.pose", "rod.pose", "left.commands.arm.ee.pose"],
                        default="left.ee.pose", help="Recorded pose whose XYZ position to plot")
    parser.add_argument("--show", action="store_true", help="Also open an interactive Matplotlib window")
    parser.add_argument("--mujoco", action="store_true", help="View trajectories in the MuJoCo task scene")
    parser.add_argument("--demo", type=int, default=0, help="Demo whose starting robot/object poses provide context (default: 0)")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "student/project.yaml").read_text())
    dataset = ROOT / config["dataset"]
    features = [args.feature]
    if args.mujoco:
        features += ["torso.joints.position", "left.arm.joints.position", "right.arm.joints.position",
                     "left.gripper.closing", "right.gripper.closing", "rod.pose", "container.pose"]
    episodes = load_dataset(dataset, features=list(dict.fromkeys(features)))
    if not episodes:
        raise ValueError(f"No demonstrations found in {dataset}")
    if not 0 <= args.demo < len(episodes):
        parser.error(f"--demo must be between 0 and {len(episodes) - 1}")

    fig = plt.figure(figsize=(8, 7), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    trajectories = []
    selected_demos = [0, 1, 2, 3, 4, 5, 6]
    
    #selected_demos = [i for i in range(0, 30)]

    for index in selected_demos:
        episode = episodes[index]
        if args.feature not in episode:
            raise ValueError(f"Demonstration {index} has no {args.feature}")
        xyz = np.asarray(episode[args.feature])[:, :3]
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError(f"Demonstration {index} has empty or nonfinite positions")
        trajectories.append(xyz)
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="red", linewidth=0.8, alpha=0.5)

    # Use equal physical scales so distances are not distorted by axis ranges.
    points = np.concatenate(trajectories)
    low, high = points.min(axis=0), points.max(axis=0)
    centre = (low + high) / 2
    radius = max(float((high - low).max()) * 0.55, 0.001)
    ax.set_xlim(centre[0] - radius, centre[0] + radius)
    ax.set_ylim(centre[1] - radius, centre[1] + radius)
    ax.set_zlim(centre[2] - radius, centre[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"{dataset.name}: {len(episodes)} demonstrations\n{args.feature} — robot base frame")
    ax.view_init(elev=25, azim=-60)

    output = ROOT / "student/Figures" / f"{dataset.name}_{args.feature.replace('.', '_')}_xyz"
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = output.with_suffix(f".{extension}")
        fig.savefig(str(path), dpi=300)
        print(f"Saved {path}")
    print(f"Plotted {len(episodes)} demonstrations ({len(points)} recorded positions).")
    if args.show:
        plt.show()
    plt.close(fig)
    if args.mujoco:
        show_mujoco(dataset, episodes, trajectories, args.demo)


if __name__ == "__main__":
    main()
