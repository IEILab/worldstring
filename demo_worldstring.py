import gradio as gr

from robot_backends.demo_sessions import build_all_sessions, build_robot_tab
from robot_backends.gradio_plot_utils import TWO_COLUMN_SLIDER_CSS

SERVER_PORT = 6040


def initial_load(*slider_values: float):
    outputs = []
    offset = 0
    for session in SESSIONS:
        count = len(session.movable_joints)
        values = slider_values[offset : offset + count]
        offset += count
        fig_gt, fig_inf = session.update_plots(*values)
        outputs.extend([fig_gt, fig_inf])
    return outputs


print("=== Loading WorldString demo sessions ===")
SESSIONS = build_all_sessions()
print("=== All sessions ready ===")

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="WorldString Interactive Demo",
    css=TWO_COLUMN_SLIDER_CSS,
) as demo:
    gr.Markdown("# Interactive WorldString Demo")
    gr.Markdown(
        "Switch tabs to control **XHand**, **Unitree Go2**, or **Unitree H1**. "
        "Each tab shows the simulator ground-truth point cloud (left) and neural inference (right)."
    )

    all_sliders = []
    all_plots = []

    with gr.Tabs():
        for session in SESSIONS:
            with gr.Tab(session.name):
                sliders, gt_plot, inf_plot = build_robot_tab(session)
                all_sliders.extend(sliders)
                all_plots.extend([gt_plot, inf_plot])

    demo.load(fn=initial_load, inputs=all_sliders, outputs=all_plots)


if __name__ == "__main__":
    print(f"Launching unified Gradio interface on port {SERVER_PORT}...")
    demo.launch(server_port=SERVER_PORT)
