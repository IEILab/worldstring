from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import torch

from robot_backends.go2_da_keypoints import MuJoCoMeshKeypointTracker
from robot_backends.gradio_plot_utils import make_point_cloud_figures
from robot_backends.inference_engine import InferenceEngine
from robot_backends.mujoco_robot import MuJoCoRobot
from robot_backends.xhand_robot import XHandRobot


POINT_CLOUD_SAMPLES = 8192
JOINT_SAFETY_SCALAR = 0.9


@dataclass
class RobotDemoSession:
    name: str
    description: str
    gt_label: str
    inf_label: str
    movable_joints: List[Dict[str, Any]]
    initial_slider_values: List[float]
    inference: InferenceEngine
    generate_gt: Callable[[Dict[str, float]], np.ndarray]
    reset_fn: Callable[[], List[float]]
    inference_postprocess: Optional[Callable[[np.ndarray], np.ndarray]] = None

    def update_plots(self, *slider_values: float) -> Tuple[go.Figure, go.Figure]:
        joint_names = [joint["name"] for joint in self.movable_joints]
        joint_values = dict(zip(joint_names, slider_values))
        points_gt = self.generate_gt(joint_values)
        points_inferred = self.inference.run(postprocess=self.inference_postprocess)
        return make_point_cloud_figures(points_gt, points_inferred, self.gt_label, self.inf_label)

    def reset_and_render(self) -> List[Any]:
        slider_values = self.reset_fn()
        fig_gt, fig_inf = self.update_plots(*slider_values)
        return slider_values + [fig_gt, fig_inf]


def _ensure_pose_dir(model_run_dir: str) -> str:
    pose_output_dir = os.path.join(model_run_dir, "demo", "current_pose")
    os.makedirs(pose_output_dir, exist_ok=True)
    return pose_output_dir


def build_xhand_session() -> RobotDemoSession:
    model_run_dir = "./ckpts/xhand_right"
    pose_output_dir = _ensure_pose_dir(model_run_dir)
    pose_current_da = os.path.join(pose_output_dir, "pose_current.da")

    robot = XHandRobot(
        urdf_path="./assets/xhand_right/urdf/xhand_right.urdf",
        mesh_dir="./assets/xhand_right/meshes",
        joint_safety_scalar=JOINT_SAFETY_SCALAR,
        root_scale=0.8,
    )
    print(f"[xhand] Found {len(robot.movable_joints)} movable joints.")

    def generate_gt(joint_values: Dict[str, float]):
        return robot.generate_pose_data(
            joint_values,
            point_cloud_samples=POINT_CLOUD_SAMPLES,
            convert_to_y_up=True,
            pose_output_path=pose_current_da,
        )

    return RobotDemoSession(
        name="XHand Right",
        description="PyBullet dexterous hand. Both panels use the training Y-up normalized frame.",
        gt_label="PyBullet Rendered",
        inf_label="WorldString (Neural) Rendered",
        movable_joints=robot.movable_joints,
        initial_slider_values=robot.get_slider_values(),
        inference=InferenceEngine(model_run_dir, "xhand_best.pth", pose_output_dir, visual_voxel_size_override=256),
        generate_gt=generate_gt,
        reset_fn=robot.reset_to_initial,
    )


def _build_mujoco_session(
    name: str,
    mjcf_path: str,
    model_run_dir: str,
    checkpoint_name: str,
    init_state_filename: str,
) -> RobotDemoSession:
    pose_output_dir = _ensure_pose_dir(model_run_dir)
    initial_joint_state_json = os.path.join(pose_output_dir, "pose_joint_state_init.json")
    init_state_da = os.path.join(pose_output_dir, init_state_filename)
    init_bounds_json = os.path.join(pose_output_dir, "init_world_min_max.json")
    pose_current_da = os.path.join(pose_output_dir, "pose_current.da")

    if not os.path.exists(init_state_da):
        raise FileNotFoundError(f"Missing reference init state: {init_state_da}")
    if not os.path.exists(init_bounds_json):
        raise FileNotFoundError(f"Missing normalization bounds: {init_bounds_json}")

    robot = MuJoCoRobot(mjcf_path, joint_safety_scalar=JOINT_SAFETY_SCALAR, root_scale=1.0)
    if os.path.exists(initial_joint_state_json):
        robot.apply_joint_state_json(initial_joint_state_json)
        print(f"[{name}] Loaded initial joint state from {initial_joint_state_json}")
    else:
        print(f"[{name}] [warn] Initial joint state not found: {initial_joint_state_json}")

    keypoint_tracker = MuJoCoMeshKeypointTracker(mjcf_path, init_state_da, init_bounds_json)
    print(f"[{name}] Found {len(robot.movable_joints)} movable joints.")

    def generate_gt(joint_values: Dict[str, float]):
        points, _, _ = robot.generate_pose_data(
            joint_values,
            point_cloud_samples=POINT_CLOUD_SAMPLES,
            convert_to_y_up=False,
        )
        keypoints = keypoint_tracker.compute_keypoints(joint_values)
        torch.save(keypoint_tracker.build_pose_record(joint_values, keypoints), pose_current_da)
        return points

    def reset_fn() -> List[float]:
        if os.path.exists(initial_joint_state_json):
            robot.apply_joint_state_json(initial_joint_state_json)
        else:
            robot.reset_to_home()
        return robot.get_slider_values()

    inference = InferenceEngine(model_run_dir, checkpoint_name, pose_output_dir)

    return RobotDemoSession(
        name=name,
        description="MuJoCo robot. Both panels use MuJoCo Z-up world coordinates.",
        gt_label="MuJoCo Rendered",
        inf_label="WorldString (Neural) Rendered",
        movable_joints=robot.movable_joints,
        initial_slider_values=robot.get_slider_values(),
        inference=inference,
        generate_gt=generate_gt,
        reset_fn=reset_fn,
        inference_postprocess=keypoint_tracker.denormalize_points,
    )


def build_go2_session() -> RobotDemoSession:
    return _build_mujoco_session(
        name="Unitree Go2",
        mjcf_path="./assets/go2/go2.xml",
        model_run_dir="./ckpts/go2",
        checkpoint_name="go2_best.pth",
        init_state_filename="go2_init_state.da",
    )


def build_h1_session() -> RobotDemoSession:
    return _build_mujoco_session(
        name="Unitree H1",
        mjcf_path="./assets/unitree_h1/h1.xml",
        model_run_dir="./ckpts/h1",
        checkpoint_name="h1_best.pth",
        init_state_filename="h1_init_state.da",
    )


def build_all_sessions() -> List[RobotDemoSession]:
    return [build_xhand_session(), build_go2_session(), build_h1_session()]


def build_robot_tab(session: RobotDemoSession) -> Tuple[List[gr.Slider], gr.Plot, gr.Plot]:
    sliders: List[gr.Slider] = []
    midpoint = (len(session.movable_joints) + 1) // 2

    gr.Markdown(f"### {session.name}")
    gr.Markdown(session.description)

    with gr.Row():
        with gr.Column(scale=2, min_width=520):
            gr.Markdown("#### Joint Controls")
            with gr.Row(elem_classes="slider-two-column-row"):
                with gr.Column(min_width=0):
                    for idx, joint in enumerate(session.movable_joints[:midpoint]):
                        sliders.append(
                            gr.Slider(
                                minimum=joint["low"],
                                maximum=joint["high"],
                                value=session.initial_slider_values[idx],
                                step=0.01,
                                label=joint["name"],
                            )
                        )
                with gr.Column(min_width=0):
                    for idx, joint in enumerate(session.movable_joints[midpoint:], start=midpoint):
                        sliders.append(
                            gr.Slider(
                                minimum=joint["low"],
                                maximum=joint["high"],
                                value=session.initial_slider_values[idx],
                                step=0.01,
                                label=joint["name"],
                            )
                        )

            with gr.Row():
                reset_btn = gr.Button("Reset to Initial Pose")
                submit_btn = gr.Button("Submit", variant="primary")

        with gr.Column(scale=3, min_width=520):
            gr.Markdown("#### Point Cloud Visualization")
            with gr.Row():
                gt_plot = gr.Plot(label=session.gt_label, show_label=True)
                inference_plot = gr.Plot(label=session.inf_label, show_label=True)

    submit_btn.click(
        fn=session.update_plots,
        inputs=sliders,
        outputs=[gt_plot, inference_plot],
        show_progress="full",
    )
    reset_btn.click(
        fn=session.reset_and_render,
        inputs=[],
        outputs=sliders + [gt_plot, inference_plot],
    )
    return sliders, gt_plot, inference_plot
