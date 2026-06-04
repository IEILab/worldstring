import os
from typing import Any, Dict, List, Tuple

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import torch
from torch.utils.data import DataLoader

from config import ConfigObject, load_config
from dataset.keypoint_dataset import VisualGridDataset
from modeling.awr_keypoint_p2 import PolytopeModel
from robot_backends.go2_da_keypoints import MuJoCoMeshKeypointTracker
from robot_backends.mujoco_robot import MuJoCoRobot


# ========== CONFIGURATION ========== #
ROBOT_NAME = "Unitree H1"
MJCF_PATH = "./assets/unitree_h1/h1.xml"
MODEL_RUN_DIR = "./ckpts/h1"
CHECKPOINT_NAME = "h1_best.pth"
ENABLE_INFERENCE = True

OUTPUT_DIR = os.path.join(MODEL_RUN_DIR, "demo")
POSE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "current_pose")
INITIAL_JOINT_STATE_JSON = os.path.join(POSE_OUTPUT_DIR, "pose_joint_state_init.json")
INIT_STATE_DA = os.path.join(POSE_OUTPUT_DIR, "h1_init_state.da")
INIT_BOUNDS_JSON = os.path.join(POSE_OUTPUT_DIR, "init_world_min_max.json")
POSE_CURRENT_DA = os.path.join(POSE_OUTPUT_DIR, "pose_current.da")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(POSE_OUTPUT_DIR, exist_ok=True)

POINT_CLOUD_SAMPLES = 8192
JOINT_SAFETY_SCALAR = 0.9
ROOT_SCALE = 1.0
CONVERT_TO_Y_UP = False  # Visualize both panels in MuJoCo Z-up world coordinates
MAX_RENDER_POINTS = 30000
SERVER_PORT = 6039


# ========== ROBOT SETUP ========== #
print(f"Loading MuJoCo model: {MJCF_PATH}")
robot = MuJoCoRobot(
    MJCF_PATH,
    joint_safety_scalar=JOINT_SAFETY_SCALAR,
    root_scale=ROOT_SCALE,
)
MOVABLE_JOINTS = robot.movable_joints
print(f"Found {len(MOVABLE_JOINTS)} movable joints.")

if os.path.exists(INITIAL_JOINT_STATE_JSON):
    robot.apply_joint_state_json(INITIAL_JOINT_STATE_JSON)
    print(f"Loaded initial joint state from {INITIAL_JOINT_STATE_JSON}")
else:
    print(f"[warn] Initial joint state not found: {INITIAL_JOINT_STATE_JSON}")

INITIAL_SLIDER_VALUES = robot.get_slider_values()

if not os.path.exists(INIT_STATE_DA):
    raise FileNotFoundError(f"Missing reference init state: {INIT_STATE_DA}")

if not os.path.exists(INIT_BOUNDS_JSON):
    raise FileNotFoundError(f"Missing normalization bounds: {INIT_BOUNDS_JSON}")

keypoint_tracker = MuJoCoMeshKeypointTracker(MJCF_PATH, INIT_STATE_DA, INIT_BOUNDS_JSON)
print(f"Loaded mesh-vertex keypoint bindings from {INIT_STATE_DA}")


# ========== MODEL SETUP ========== #
model = None
config = None
device = "cpu"

if ENABLE_INFERENCE:
    print("--- Setting up Inference Model ---")
    config_path = os.path.join(MODEL_RUN_DIR, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")

    config_dict = load_config(config_path)
    config = ConfigObject(config_dict)
    config.data.data_root = POSE_OUTPUT_DIR

    checkpoint_path = os.path.join(MODEL_RUN_DIR, CHECKPOINT_NAME)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    init_factor = config.data.train_voxel_size / config.data.init_voxel_size
    init_voxel = torch.randint(0, config.data.init_voxel_size, (config.model.pos_dim, 3))
    init_voxel = init_voxel * init_factor

    model = PolytopeModel(
        init_voxel,
        config.model.hidden_dim,
        tau=config.model.temperature,
        node_attn_layers=config.model.node_attn_layers,
        joint_attn_layers=config.model.joint_attn_layers,
        voxel_attn_layers=config.model.voxel_attn_layers,
    )

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print("--- Model loaded successfully ---")


def generate_ground_truth_pcd(joint_values: Dict[str, float]) -> np.ndarray:
    points, link_data, _ = robot.generate_pose_data(
        joint_values,
        point_cloud_samples=POINT_CLOUD_SAMPLES,
        convert_to_y_up=CONVERT_TO_Y_UP,
    )
    keypoints = keypoint_tracker.compute_keypoints(joint_values)
    pose_record = keypoint_tracker.build_pose_record(joint_values, keypoints)
    torch.save(pose_record, POSE_CURRENT_DA)
    return points


def run_model_inference() -> np.ndarray:
    if not ENABLE_INFERENCE or model is None or config is None:
        return np.empty((0, 3), dtype=np.float32)

    visual_voxel_size = config.data.visual_voxel_size
    train_voxel_size = config.data.train_voxel_size
    scale_factor = train_voxel_size / visual_voxel_size

    visual_grid = VisualGridDataset(
        config,
        visual_voxel_size,
        sample_batch=config.pipeline.visual_sample_size,
        gt_size=train_voxel_size,
    )
    visual_loader = DataLoader(visual_grid, batch_size=1, num_workers=0, shuffle=False)

    visual_voxel = torch.zeros(
        (visual_voxel_size, visual_voxel_size, visual_voxel_size),
        device=device,
    ).long()
    autocast_device = "cuda" if device == "cuda" else "cpu"
    with torch.no_grad():
        for sample_points, sample_joints in visual_loader:
            sample_points = sample_points.to(device)
            sample_joints = sample_joints.to(device)

            with torch.autocast(device_type=autocast_device, dtype=torch.bfloat16):
                sample_points_emb = model.pos_enc(sample_points.float())
                pred_logits = model(sample_points_emb, sample_joints)

            pred_logits = pred_logits.float()
            predicted = pred_logits.argmax(dim=-1)[0]

            x, y, z = (sample_points[0] / scale_factor).T.long().clamp(0, visual_voxel_size - 1)
            visual_voxel[x, y, z] = predicted

    visual_indices = (visual_voxel == 1).nonzero(as_tuple=False).cpu().numpy()
    scaled_indices = (visual_indices + 0.5) / visual_voxel_size - 0.5
    return keypoint_tracker.denormalize_points(scaled_indices).astype(np.float32)


def prepare_points_for_plot(points: np.ndarray, max_points: int = MAX_RENDER_POINTS) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    indices = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int64)
    return points[indices]


def add_point_cloud_trace(
    fig: go.Figure,
    points: np.ndarray,
    name: str,
    colorscale: List[List[Any]],
) -> None:
    if points.size == 0:
        return

    render_points = prepare_points_for_plot(points)
    depth_color = render_points[:, 2]
    fig.add_trace(
        go.Scatter3d(
            x=render_points[:, 0],
            y=render_points[:, 1],
            z=render_points[:, 2],
            mode="markers",
            marker=dict(
                size=2.2,
                color=depth_color,
                colorscale=colorscale,
                opacity=0.92,
                line=dict(width=0),
            ),
            name=name,
            hoverinfo="skip",
        )
    )


def update_plots(*args: Any) -> Tuple[go.Figure, go.Figure]:
    joint_names = [joint["name"] for joint in MOVABLE_JOINTS]
    joint_values_dict = dict(zip(joint_names, args))

    points_gt = generate_ground_truth_pcd(joint_values_dict)
    points_inferred = run_model_inference()

    fig_gt = go.Figure()
    fig_inf = go.Figure()

    add_point_cloud_trace(
        fig_gt,
        points_gt,
        "MuJoCo Rendered",
        [[0.0, "rgb(43, 111, 214)"], [0.55, "rgb(91, 151, 236)"], [1.0, "rgb(176, 210, 255)"]],
    )
    add_point_cloud_trace(
        fig_inf,
        points_inferred,
        "WorldString (Neural) Rendered",
        [[0.0, "rgb(204, 61, 46)"], [0.55, "rgb(244, 103, 82)"], [1.0, "rgb(255, 182, 155)"]],
    )

    all_points = (
        np.vstack([points_gt, points_inferred])
        if points_inferred.size > 0 and points_gt.size > 0
        else (points_gt if points_gt.size > 0 else points_inferred)
    )
    if all_points.size > 0:
        min_b, max_b = all_points.min(axis=0), all_points.max(axis=0)
        center = (max_b + min_b) / 2.0
        max_dim = (max_b - min_b).max()
        view_dim = max(max_dim * 1.35, 0.24)
        half_dim = view_dim / 2.0
        axis_style = dict(visible=False, showgrid=False, zeroline=False, showbackground=False)
        scene_config = dict(
            xaxis=dict(axis_style, range=[center[0] - half_dim, center[0] + half_dim]),
            yaxis=dict(axis_style, range=[center[1] - half_dim, center[1] + half_dim]),
            zaxis=dict(axis_style, range=[center[2] - half_dim, center[2] + half_dim]),
            aspectmode="cube",
        )
    else:
        axis_style = dict(visible=False, showgrid=False, zeroline=False, showbackground=False)
        scene_config = dict(
            xaxis=dict(axis_style, range=[-0.2, 0.2]),
            yaxis=dict(axis_style, range=[-0.2, 0.2]),
            zaxis=dict(axis_style, range=[-0.2, 0.2]),
            aspectmode="cube",
        )

    common_layout = dict(
        height=520,
        margin=dict(l=0, r=0, b=0, t=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=False,
        scene_camera=dict(
            eye=dict(x=1.25, y=-1.75, z=0.9),
            projection=dict(type="orthographic"),
        ),
        scene=scene_config,
    )

    fig_gt.update_layout(**common_layout)
    fig_inf.update_layout(**common_layout)
    return fig_gt, fig_inf


TWO_COLUMN_SLIDER_CSS = """
.slider-two-column-row {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
    gap: 16px !important;
    align-items: start !important;
}
.slider-two-column-row > div {
    min-width: 0 !important;
    width: 100% !important;
}
@media (max-width: 900px) {
    .slider-two-column-row {
        grid-template-columns: 1fr !important;
    }
}
"""

with gr.Blocks(theme=gr.themes.Soft(), title=f"{ROBOT_NAME} Pose Controller", css=TWO_COLUMN_SLIDER_CSS) as demo:
    gr.Markdown("# Interactive WorldString Demo (MuJoCo)")
    gr.Markdown(
        f"Control **{ROBOT_NAME}** joint angles with the sliders. "
        "Left: MuJoCo mesh point cloud. Right: neural inference from the trained model."
    )

    with gr.Row():
        with gr.Column(scale=2, min_width=520):
            gr.Markdown("### Joint Controls")
            sliders = []
            midpoint = (len(MOVABLE_JOINTS) + 1) // 2
            with gr.Row(elem_classes="slider-two-column-row"):
                with gr.Column(min_width=0):
                    for idx, joint in enumerate(MOVABLE_JOINTS[:midpoint]):
                        sliders.append(
                            gr.Slider(
                                minimum=joint["low"],
                                maximum=joint["high"],
                                value=INITIAL_SLIDER_VALUES[idx],
                                step=0.01,
                                label=joint["name"],
                            )
                        )
                with gr.Column(min_width=0):
                    for idx, joint in enumerate(MOVABLE_JOINTS[midpoint:], start=midpoint):
                        sliders.append(
                            gr.Slider(
                                minimum=joint["low"],
                                maximum=joint["high"],
                                value=INITIAL_SLIDER_VALUES[idx],
                                step=0.01,
                                label=joint["name"],
                            )
                        )

            with gr.Row():
                reset_btn = gr.Button("Reset to Initial Pose")
                submit_btn = gr.Button("Submit", variant="primary")

        with gr.Column(scale=3, min_width=520):
            gr.Markdown("### Point Cloud Visualization")
            with gr.Row():
                gt_plot = gr.Plot(label="MuJoCo Rendered", show_label=True)
                inference_plot = gr.Plot(label="AWR (Neural) Rendered", show_label=True)

    def reset_and_render():
        if os.path.exists(INITIAL_JOINT_STATE_JSON):
            robot.apply_joint_state_json(INITIAL_JOINT_STATE_JSON)
        else:
            robot.reset_to_home()
        initial_slider_values = robot.get_slider_values()
        new_gt_plot, new_inf_plot = update_plots(*initial_slider_values)
        return initial_slider_values + [new_gt_plot, new_inf_plot]

    submit_btn.click(fn=update_plots, inputs=sliders, outputs=[gt_plot, inference_plot], show_progress="full")
    reset_btn.click(fn=reset_and_render, inputs=[], outputs=sliders + [gt_plot, inference_plot])
    demo.load(fn=update_plots, inputs=sliders, outputs=[gt_plot, inference_plot])


if __name__ == "__main__":
    print("Launching Gradio Interface...")
    demo.launch(server_port=SERVER_PORT)
