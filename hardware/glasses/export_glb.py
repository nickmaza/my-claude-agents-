"""Convert every STL in stl/ to GLB in glb/ (plus assembled GLBs of both versions).

GLB is in metres (the glTF standard), so parts open at real size in any viewer.
"""
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh

import glasses as g

HERE = Path(__file__).resolve().parent
OUT = HERE / "glb"
COLORS = {"camera_lid": (192, 102, 43, 255), "pi_tray": (91, 99, 112, 255)}
BLACK = (40, 43, 48, 255)


def colored(m, name):
    c = next((v for k, v in COLORS.items() if name.startswith(k)), BLACK)
    m.apply_scale(0.001)                                    # mm -> m
    m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile(c, (len(m.faces), 1)))
    return m


def to_y_up(m):
    """Assembled parts use Y up already; flip Z so +Z is forward, as glTF viewers expect."""
    m = m.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, (0, 1, 0)))
    return m


def cq_mesh(shape):
    v, f = shape.val().tessellate(0.05, 0.1)
    return trimesh.Trimesh([(p.x, p.y, p.z) for p in v], f)


def assembly_scene(meshy):
    import meshy_arm, meshy_frame, meshy_tray
    scene = trimesh.Scene()
    if meshy:
        frame = meshy_frame.build(HERE / "meshy" / "meshy_source.stl")
        entries = frame.metadata["entries"]
        arm = meshy_arm.build(HERE / "meshy" / "meshy_arm_source.stl")
        tray = meshy_tray.build(HERE / "meshy" / "meshy_tray_source.stl")
        cam_y0, wall = meshy_frame.CAM_Y0, meshy_frame.FRONT_WALL
        parts = [("frame", frame)]
    else:
        entries = {s: g.socket_entry(s) for s in (-1, 1)}
        arm, tray = cq_mesh(g.arm()), cq_mesh(g.pi_tray())
        cam_y0, wall = g.CAM_Y0, g.T
        parts = [("frame", cq_mesh(g.frame())), ("nose", cq_mesh(g.nose_rest(g.NOSE_SIZES["M"])))]
    for s in (-1, 1):
        a = arm.copy()
        a.apply_transform(trimesh.transformations.rotation_matrix(np.radians(s * g.SPLAY), (0, 1, 0)))
        a.apply_translation(entries[s])
        parts.append((f"arm_{'left' if s < 0 else 'right'}", a))
    t = tray.copy()
    t.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-g.SPLAY), (0, 1, 0)))
    t.apply_translation(entries[-1])
    parts.append(("pi_tray", t))
    lid = g.camera_lid().rotate((0, 0, 0), (0, 1, 0), 180).translate(
        (0, cam_y0 - 0.05, wall + 1 + g.CAM_BACK_SPACE + g.CAM_LID_T))
    parts.append(("camera_lid", cq_mesh(lid)))
    for name, m in parts:
        scene.add_geometry(colored(to_y_up(m), name), node_name=name, geom_name=name)
    return scene


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for stl in sorted((HERE / "stl").glob("*.stl")):
        m = trimesh.load(stl, force="mesh")
        colored(m, stl.stem).export(OUT / f"{stl.stem}.glb")
        print(f"glb/{stl.stem}.glb")
    for meshy, name in ((False, "assembly_cad"), (True, "assembly_meshy")):
        assembly_scene(meshy).export(OUT / f"{name}.glb")
        print(f"glb/{name}.glb")
