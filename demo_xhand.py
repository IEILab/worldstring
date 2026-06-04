import gradio as gr
import pybullet as p
import pybullet_data
import numpy as np
import math
import os
import torch
from typing import List, Dict, Any, Tuple
import plotly.graph_objects as go
import open3d as o3d
from torch.utils.data import DataLoader

from dataset.keypoint_dataset import VisualGridDataset
from modeling.awr_keypoint_p2 import PolytopeModel
from config import load_config, ConfigObject


# ========== CONFIGURATION ========== #
# --- Robot and Data Paths ---
URDF_PATH = "./assets/xhand_right/urdf/xhand_right.urdf"
MESH_DIR = "./assets/xhand_right/meshes"
MODEL_RUN_DIR = "./ckpts/xhand_right" # <<< IMPORTANT: SET THIS PATH
CHECKPOINT_NAME = "xhand_best.pth" 
ENABLE_INFERENCE = True 
OUTPUT_DIR = os.path.join(MODEL_RUN_DIR, "demo") # Directory for saving current pose
POSE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "current_pose")
os.makedirs(OUTPUT_DIR, exist_ok=True) # Ensure the output directory exists
os.makedirs(POSE_OUTPUT_DIR, exist_ok=True)

# --- Visualization Parameters ---
POINT_CLOUD_SAMPLES = 8192
JOINT_SAFETY_SCALAR = 0.9
ROOT_SCALE = 0.8
MAX_RENDER_POINTS = 30000


# ========== PYBULLET SETUP ========== #
p.connect(p.DIRECT)
print("Successfully connected to PyBullet in DIRECT mode.")
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
hand_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0], useFixedBase=True, flags=p.URDF_MERGE_FIXED_LINKS)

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
    config.data.visual_voxel_size = 256

    checkpoint_path = os.path.join(MODEL_RUN_DIR, CHECKPOINT_NAME)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Initialize Model from config (Updated based on new script)
    init_factor = config.data.train_voxel_size / config.data.init_voxel_size
    
    init_voxel = torch.randint(0, config.data.init_voxel_size, (config.model.pos_dim, 3))
    init_voxel = init_voxel * init_factor
    
    # NEW: Create init_joint as required by the new model constructor
    # init_joint = torch.randint(0, config.data.init_voxel_size, (config.model.joint_dim, 3))
    # init_joint = init_joint * init_factor
    
    model = PolytopeModel(init_voxel, config.model.hidden_dim, 
                            tau=config.model.temperature, 
                            node_attn_layers=config.model.node_attn_layers, 
                            joint_attn_layers=config.model.joint_attn_layers, 
                            voxel_attn_layers=config.model.voxel_attn_layers)
    
    print(f"Loading checkpoint: {checkpoint_path}")
    # Using weights_only=False because the saved dictionary contains more than just the state_dict
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval() # Set model to evaluation mode
    print("--- Model loaded successfully ---")

def get_movable_joints_info(robot_id: int) -> List[Dict[str, Any]]:
    joint_info_list = []
    num_joints = p.getNumJoints(robot_id)
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i)
        joint_id, joint_name, joint_type = info[0], info[1].decode('utf-8'), info[2]

        if joint_type in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
            lo, hi = info[8:10]
            if lo > hi: lo, hi = -math.pi, math.pi
            span = hi - lo
            safe_lo = lo + (1 - JOINT_SAFETY_SCALAR) * span / 2
            safe_hi = hi - (1 - JOINT_SAFETY_SCALAR) * span / 2
            initial_value = np.clip(0.0, safe_lo, safe_hi)
            joint_info_list.append({
                'id': joint_id, 'name': joint_name,
                'low': round(safe_lo, 2), 'high': round(safe_hi, 2),
                'initial': round(initial_value, 2)
            })
    return joint_info_list

MOVABLE_JOINTS = get_movable_joints_info(hand_id)
print(f"Found {len(MOVABLE_JOINTS)} movable joints.")

def T_from_pos_quat(pos: List[float], quat_xyzw: List[float]) -> np.ndarray:
    # ... (function is unchanged)
    R_flat = p.getMatrixFromQuaternion(quat_xyzw)
    R_mat = np.array(R_flat, dtype=np.float64).reshape(3, 3)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_mat
    T[:3, 3] = np.array(pos, dtype=np.float64)
    return T

def gather_link_data(robot_id: int) -> Dict[int, Dict[str, Any]]:
    link_data = {}
    num_joints = p.getNumJoints(robot_id)
    base_pos, base_quat = p.getBasePositionAndOrientation(robot_id)
    link_data[-1] = {
        'T': T_from_pos_quat(base_pos, base_quat),
    }
    for link_idx in range(num_joints):
        ls = p.getLinkState(robot_id, link_idx, computeForwardKinematics=True)
        link_pos, link_quat = ls[4], ls[5]
        link_data[link_idx] = {
            'T': T_from_pos_quat(link_pos, link_quat),
        }
    return link_data

def get_leaf_link_indices(robot_id: int) -> List[int]:
    """Returns link indices that have no children, matching data/batch_fk_pc.py."""
    num_joints = p.getNumJoints(robot_id)
    child_count = {idx: 0 for idx in range(num_joints)}
    for child_idx in range(num_joints):
        parent_idx = p.getJointInfo(robot_id, child_idx)[16]
        if parent_idx in child_count:
            child_count[parent_idx] += 1
    return sorted([idx for idx, cnt in child_count.items() if cnt == 0])

def get_mesh_scale_from_visual_tuple(vrec: tuple) -> np.ndarray:
    if len(vrec) > 9 and isinstance(vrec[9], (list, tuple)) and len(vrec[9]) == 3:
        return np.array(vrec[9], dtype=np.float64)
    return np.array([1.0, 1.0, 1.0], dtype=np.float64)

def resolve_mesh_path(raw_filename: str) -> str | None:
    if os.path.isabs(raw_filename) and os.path.exists(raw_filename):
        return raw_filename

    if raw_filename.startswith("package://"):
        rest = raw_filename[len("package://"):]
        after_package = rest.split("/", 1)[1] if "/" in rest else os.path.basename(rest)
        candidates = [
            os.path.join(MESH_DIR, after_package),
            os.path.join(MESH_DIR, os.path.basename(after_package)),
        ]
    else:
        candidates = [
            os.path.join(MESH_DIR, raw_filename),
            os.path.join(MESH_DIR, os.path.basename(raw_filename)),
        ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None

def load_mesh_any(path: str) -> o3d.geometry.TriangleMesh | None:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".dae":
        try:
            import trimesh
            trimesh_mesh = trimesh.load(path, force="mesh")
            if isinstance(trimesh_mesh, trimesh.Scene):
                meshes = [geom for geom in trimesh_mesh.geometry.values() if hasattr(geom, "faces")]
                if not meshes:
                    return None
                trimesh_mesh = trimesh.util.concatenate(meshes)
            if trimesh_mesh.vertices is None or trimesh_mesh.faces is None:
                return None

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(np.asarray(trimesh_mesh.vertices))
            mesh.triangles = o3d.utility.Vector3iVector(np.asarray(trimesh_mesh.faces))
            mesh.compute_vertex_normals()
            return mesh
        except Exception as exc:
            print(f"[warn] Trimesh failed to load {path}: {exc}")

    mesh = o3d.io.read_triangle_mesh(path)
    if mesh.is_empty():
        return None
    return mesh

def build_world_meshes_by_link(
    robot_id: int,
    link_data: Dict[int, Dict[str, Any]],
) -> Tuple[List[o3d.geometry.TriangleMesh], Dict[int, o3d.geometry.TriangleMesh]]:
    all_world_meshes = []
    link_meshes_world: Dict[int, o3d.geometry.TriangleMesh] = {}
    vis_data = p.getVisualShapeData(robot_id)
    for vrec in vis_data:
        link_idx, geom_type, filename_bytes = vrec[1], vrec[2], vrec[4]
        if geom_type != p.GEOM_MESH or not filename_bytes:
            continue

        resolved_filename = resolve_mesh_path(filename_bytes.decode('utf-8'))
        if resolved_filename is None:
            continue

        mesh = load_mesh_any(resolved_filename)
        if mesh is None or mesh.is_empty():
            continue

        mesh_scale = get_mesh_scale_from_visual_tuple(vrec)
        scale_matrix = np.eye(4, dtype=np.float64)
        scale_matrix[0, 0], scale_matrix[1, 1], scale_matrix[2, 2] = mesh_scale
        mesh.transform(scale_matrix)

        T_link_world = link_data[link_idx]['T']
        T_visual_link = T_from_pos_quat(vrec[5], vrec[6])
        mesh.transform(T_link_world @ T_visual_link)

        link_meshes_world.setdefault(link_idx, o3d.geometry.TriangleMesh())
        link_meshes_world[link_idx] += mesh
        all_world_meshes.append(mesh)

    return all_world_meshes, link_meshes_world

def apply_root_scale(
    link_data: Dict[int, Dict[str, Any]],
    meshes: List[o3d.geometry.TriangleMesh],
    link_meshes_world: Dict[int, o3d.geometry.TriangleMesh],
) -> None:
    if abs(ROOT_SCALE - 1.0) <= 1e-12:
        return

    scale_matrix = np.eye(4, dtype=np.float64)
    scale_matrix[0, 0] = scale_matrix[1, 1] = scale_matrix[2, 2] = ROOT_SCALE
    for mesh in meshes:
        mesh.transform(scale_matrix)
    for mesh in link_meshes_world.values():
        mesh.transform(scale_matrix)

    for data in link_data.values():
        scaled_T = data['T'].copy()
        scaled_T[:3, 3] *= ROOT_SCALE
        data['T'] = scaled_T
        data['pos'] = data['pos'] * ROOT_SCALE

def build_keypoints(
    link_data: Dict[int, Dict[str, Any]],
    link_meshes_world: Dict[int, o3d.geometry.TriangleMesh],
    leaf_link_indices: List[int],
) -> torch.Tensor:
    sorted_link_indices = sorted(link_data.keys())
    base_keypoints = torch.stack(
        [torch.from_numpy(link_data[idx]['pos']).float() for idx in sorted_link_indices],
        dim=0,
    )

    tip_keypoints = []
    for tip_idx in leaf_link_indices:
        if tip_idx not in link_data:
            continue

        tip_pos = link_data[tip_idx]['pos']
        tip_mesh = link_meshes_world.get(tip_idx)
        if tip_mesh is not None and len(tip_mesh.vertices) > 0:
            verts = np.asarray(tip_mesh.vertices, dtype=np.float64)
            d2 = np.sum((verts - tip_pos.reshape(1, 3)) ** 2, axis=1)
            tip_vertex = verts[int(np.argmax(d2))]
            tip_keypoints.append(torch.from_numpy(tip_vertex).float())
        else:
            tip_keypoints.append(torch.from_numpy(tip_pos).float())

    if not tip_keypoints:
        return base_keypoints

    return torch.cat([base_keypoints, torch.stack(tip_keypoints, dim=0)], dim=0)

def generate_ground_truth_pcd(joint_values: Dict[str, float], convert_to_y_up: bool) -> np.ndarray:
    # 1. Set robot joint angles and save pose data
    for joint_info in MOVABLE_JOINTS:
        value = joint_values.get(joint_info['name'], 0.0)
        p.resetJointState(hand_id, joint_info['id'], value)
    p.stepSimulation()

    link_data = gather_link_data(hand_id)

    # 2. Coordinate frame conversion if requested
    if convert_to_y_up:
        T_convert = np.array([[1,0,0,0], [0,0,1,0], [0,-1,0,0], [0,0,0,1]], dtype=np.float64)
        for link_idx in link_data:
            link_data[link_idx]['T'] = T_convert @ link_data[link_idx]['T']
            link_data[link_idx]['pos'] = link_data[link_idx]['T'][:3, 3].copy()
            link_data[link_idx]['rotation'] = link_data[link_idx]['T'][:3, :3].copy()
    else:
        for link_idx in link_data:
            link_data[link_idx]['pos'] = link_data[link_idx]['T'][:3, 3].copy()
            link_data[link_idx]['rotation'] = link_data[link_idx]['T'][:3, :3].copy()

    # 3. Load, transform, and combine all visual meshes
    all_world_meshes, link_meshes_world = build_world_meshes_by_link(hand_id, link_data)
    apply_root_scale(link_data, all_world_meshes, link_meshes_world)
    leaf_link_indices = get_leaf_link_indices(hand_id)
    keypoints = build_keypoints(link_data, link_meshes_world, leaf_link_indices)

    # 4. Sample point cloud
    points = np.empty((0, 3), dtype=np.float32)
    if all_world_meshes:
        combined_mesh = sum(all_world_meshes, o3d.geometry.TriangleMesh())
        if not combined_mesh.is_empty():
            pcd = combined_mesh.sample_points_uniformly(POINT_CLOUD_SAMPLES)
            points = np.asarray(pcd.points, dtype=np.float32)

    for key in link_data:
        link_data[key]['T'] = torch.from_numpy(link_data[key]['T']).float()
        link_data[key]['pos'] = torch.from_numpy(link_data[key]['pos']).float()
        link_data[key]['rotation'] = torch.from_numpy(link_data[key]['rotation']).float()
    torch.save({"fk_joints": link_data, "keypoints": keypoints}, os.path.join(POSE_OUTPUT_DIR, "pose_current.da"))
    return points

def run_model_inference() -> np.ndarray:
    """Runs the loaded model on the current pose and returns the generated point cloud."""
    if not ENABLE_INFERENCE or model is None or config is None:
        return np.empty((0, 3), dtype=np.float32)

    visual_voxel_size = config.data.visual_voxel_size
    train_voxel_size = config.data.train_voxel_size
    scale_factor = train_voxel_size / visual_voxel_size

    visual_grid = VisualGridDataset(config, visual_voxel_size, sample_batch=config.pipeline.visual_sample_size, gt_size=train_voxel_size)
    visual_loader = DataLoader(visual_grid, batch_size=1, num_workers=0, shuffle=False)

    visual_voxel = torch.zeros((visual_voxel_size, visual_voxel_size, visual_voxel_size), device=device).long()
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
    return scaled_indices.astype(np.float32)

def prepare_points_for_plot(points: np.ndarray, max_points: int = MAX_RENDER_POINTS) -> np.ndarray:
    """Keep Plotly responsive and avoid dense voxel predictions turning into a solid blob."""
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
    fig.add_trace(go.Scatter3d(
        x=render_points[:, 0],
        y=render_points[:, 1],
        z=render_points[:, 2],
        mode='markers',
        marker=dict(
            size=2.2,
            color=depth_color,
            colorscale=colorscale,
            opacity=0.92,
            line=dict(width=0),
        ),
        name=name,
        hoverinfo='skip',
    ))

def update_plots(*args: Any) -> Tuple[go.Figure, go.Figure]:
    """Main callback to generate GT and inferred point clouds and create two separate plots."""
    slider_values = args
    convert_to_y_up = True
    joint_names = [j['name'] for j in MOVABLE_JOINTS]
    joint_values_dict = dict(zip(joint_names, slider_values))
    
    # 1. Generate Ground Truth Point Cloud (and save pose data)
    points_gt = generate_ground_truth_pcd(joint_values_dict, convert_to_y_up)
    
    # 2. Run Inference to get Rendered Point Cloud
    points_inferred = run_model_inference()

    # 3. Create two separate Plotly figures
    fig_gt = go.Figure()
    fig_inf = go.Figure()
    
    add_point_cloud_trace(
        fig_gt,
        points_gt,
        'PyBullet Rendered',
        [[0.0, 'rgb(43, 111, 214)'], [0.55, 'rgb(91, 151, 236)'], [1.0, 'rgb(176, 210, 255)']],
    )
    add_point_cloud_trace(
        fig_inf,
        points_inferred,
        'WorldString (Neural) Rendered',
        [[0.0, 'rgb(204, 61, 46)'], [0.55, 'rgb(244, 103, 82)'], [1.0, 'rgb(255, 182, 155)']],
    )

    # 4. Configure plot layouts using shared boundaries for direct comparison
    all_points = np.vstack([points_gt, points_inferred]) if points_inferred.size > 0 and points_gt.size > 0 else (points_gt if points_gt.size > 0 else points_inferred)
    if all_points.size > 0:
        min_b, max_b = all_points.min(axis=0), all_points.max(axis=0)
        center = (max_b + min_b) / 2.0
        max_dim = (max_b - min_b).max()
        view_dim = max(max_dim * 1.35, 0.24)
        half_dim = view_dim / 2.0
        axis_style = dict(visible=False, showgrid=False, zeroline=False, showbackground=False)
        scene_config = dict(
            xaxis=dict(axis_style, range=[center[0]-half_dim, center[0]+half_dim]),
            yaxis=dict(axis_style, range=[center[1]-half_dim, center[1]+half_dim]),
            zaxis=dict(axis_style, range=[center[2]-half_dim, center[2]+half_dim]),
            aspectmode='cube',
        )
    else:
        axis_style = dict(visible=False, showgrid=False, zeroline=False, showbackground=False)
        scene_config = dict(
            xaxis=dict(axis_style, range=[-0.2, 0.2]),
            yaxis=dict(axis_style, range=[-0.2, 0.2]),
            zaxis=dict(axis_style, range=[-0.2, 0.2]),
            aspectmode='cube',
        )

    common_layout = dict(
        height=520,
        margin=dict(l=0, r=0, b=0, t=0),
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=False,
        scene_camera=dict(
            eye=dict(x=1.25, y=-1.75, z=0.9),
            projection=dict(type='orthographic'),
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

with gr.Blocks(theme=gr.themes.Soft(), title="XHand Pose Controller", css=TWO_COLUMN_SLIDER_CSS) as demo:
    gr.Markdown("# Interactive WorldString Demo")
    gr.Markdown("Move sliders to control joint angles. The plots show the ground truth point cloud (left) from the robot mesh and the inferred point cloud from the trained model (right).")

    with gr.Row():
        with gr.Column(scale=2, min_width=520):
            gr.Markdown("### Joint Controls")
            sliders = []
            midpoint = (len(MOVABLE_JOINTS) + 1) // 2
            with gr.Row(elem_classes="slider-two-column-row"):
                with gr.Column(min_width=0):
                    for joint in MOVABLE_JOINTS[:midpoint]:
                        sliders.append(gr.Slider(minimum=joint['low'], maximum=joint['high'], value=joint['initial'], step=0.01, label=joint['name']))
                with gr.Column(min_width=0):
                    for joint in MOVABLE_JOINTS[midpoint:]:
                        sliders.append(gr.Slider(minimum=joint['low'], maximum=joint['high'], value=joint['initial'], step=0.01, label=joint['name']))
            
            with gr.Row():
                reset_btn = gr.Button("Reset to Initial Pose")
                submit_btn = gr.Button("Submit", variant="primary")

        with gr.Column(scale=3, min_width=520):
            gr.Markdown("### Point Cloud Visualization")
            with gr.Row():
                gt_plot = gr.Plot(label="PyBullet Rendered", show_label=True)
                inference_plot = gr.Plot(label="AWR (Neural) Rendered", show_label=True)

    def reset_and_render():
        initial_slider_values = [joint['initial'] for joint in MOVABLE_JOINTS]
        new_gt_plot, new_inf_plot = update_plots(*initial_slider_values)
        return initial_slider_values + [new_gt_plot, new_inf_plot]

    all_inputs = sliders
    all_outputs = [gt_plot, inference_plot] # The two plots are the outputs

    submit_btn.click(fn=update_plots, inputs=all_inputs, outputs=all_outputs, show_progress='full')
    reset_outputs_with_sliders = sliders + all_outputs
    reset_btn.click(fn=reset_and_render, inputs=[], outputs=reset_outputs_with_sliders)

    demo.load(fn=update_plots, inputs=all_inputs, outputs=all_outputs)

if __name__ == "__main__":
    print("Launching Gradio Interface...")
    demo.launch(server_port=6037) 
    print("Gradio server stopped. Disconnecting from PyBullet.")
    p.disconnect()