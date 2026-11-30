# == IMPORTS ==
import json
import math
import random
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import List

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator, model_validator
from PySide6.QtCore import QObject, QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMenu

# == SETTINGS ==
BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "source"
TEXTURES_DIR = BASE_DIR / "textures"
HOST, PORT = "127.0.0.1", 8765
URL = f"http://{HOST}:{PORT}"
SIZE = (340, 460)  # Capri window in px
LINES = [
    "Netrunner Capri, online.",
    "Need a Meet or a Join? Right-click me.",
    "Zeros and ones. My favorite company.",
    "Scanning the desktop. Nothing suspicious. Yet.",
    "Packet-hopped. Don't mind me.",
]


# == AUTO-RIGGING (GLB SKELETON & ANIMATION BAKER) ==
def _quat_from_euler(rx: float, ry: float, rz: float) -> list[float]:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return [
        float(sx * cy * cz - cx * sy * sz),
        float(cx * sy * cz + sx * cy * sz),
        float(cx * cy * sz - sx * sy * cz),
        float(cx * cy * cz + sx * sy * sz),
    ]


def _align4(buf: bytearray) -> None:
    while len(buf) % 4 != 0:
        buf.append(0)


def rig_glb(src_path: Path, out_path: Path) -> None:
    raw = src_path.read_bytes()
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        raise ValueError("Input file is not a valid glTF 2.0 binary (.glb).")

    json_len, _ = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_chunk_offset = 20 + json_len
    bin_len, _ = struct.unpack("<II", raw[bin_chunk_offset : bin_chunk_offset + 8])
    bin_data = bytearray(raw[bin_chunk_offset + 8 : bin_chunk_offset + 8 + bin_len])
    _align4(bin_data)

    def read_accessor(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp_map = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
        type_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
        dt = comp_map[acc["componentType"]]
        n_comp = type_map[acc["type"]]
        count = acc["count"]
        arr = np.frombuffer(
            bin_data[offset : offset + count * n_comp * np.dtype(dt).itemsize], dtype=dt
        )
        return arr.reshape(count, n_comp) if n_comp > 1 else arr.copy()

    def append_buffer_view(arr: np.ndarray, target: int | None = None) -> int:
        _align4(bin_data)
        byte_offset = len(bin_data)
        raw_bytes = np.ascontiguousarray(arr).tobytes()
        bin_data.extend(raw_bytes)
        _align4(bin_data)
        bv = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        gltf["bufferViews"].append(bv)
        return len(gltf["bufferViews"]) - 1

    def append_accessor(
        bv_idx: int,
        comp_type: int,
        count: int,
        acc_type: str,
        min_v: list[float] | None = None,
        max_v: list[float] | None = None,
    ) -> int:
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        }
        if min_v is not None:
            acc["min"] = [float(x) for x in min_v]
        if max_v is not None:
            acc["max"] = [float(x) for x in max_v]
        gltf["accessors"].append(acc)
        return len(gltf["accessors"]) - 1

    all_positions = [
        read_accessor(prim["attributes"]["POSITION"])
        for mesh in gltf.get("meshes", [])
        for prim in mesh.get("primitives", [])
    ]
    pts = np.vstack(all_positions)
    min_xyz, max_xyz = pts.min(axis=0), pts.max(axis=0)
    cx = float((min_xyz[0] + max_xyz[0]) * 0.5)
    cz = float((min_xyz[2] + max_xyz[2]) * 0.5)
    y0, y1 = float(min_xyz[1]), float(max_xyz[1])
    h = y1 - y0
    w = float(max_xyz[0] - min_xyz[0])

    joint_specs = [
        {"name": "Root", "parent": -1, "t": [cx, y0, cz]},
        {"name": "Hips", "parent": 0, "t": [0.0, 0.38 * h, 0.0]},
        {"name": "Spine", "parent": 1, "t": [0.0, 0.24 * h, 0.0]},
        {"name": "Head", "parent": 2, "t": [0.0, 0.22 * h, 0.0]},
        {"name": "Arm_L", "parent": 2, "t": [-0.22 * w, 0.16 * h, 0.0]},
        {"name": "Arm_R", "parent": 2, "t": [0.22 * w, 0.16 * h, 0.0]},
        {"name": "Leg_L", "parent": 1, "t": [-0.12 * w, 0.0, 0.0]},
        {"name": "Leg_R", "parent": 1, "t": [0.12 * w, 0.0, 0.0]},
    ]

    world_pos = np.zeros((len(joint_specs), 3), dtype=np.float32)
    ibm = np.zeros((len(joint_specs), 4, 4), dtype=np.float32)
    for idx, j in enumerate(joint_specs):
        p = j["parent"]
        local_t = np.array(j["t"], dtype=np.float32)
        world_pos[idx] = local_t if p < 0 else world_pos[p] + local_t
        m = np.eye(4, dtype=np.float32)
        m[3, :3] = -world_pos[idx]
        ibm[idx] = m

    ibm_bv = append_buffer_view(ibm.reshape(-1, 16))
    ibm_acc = append_accessor(ibm_bv, 5126, len(joint_specs), "MAT4")

    base_node_idx = len(gltf["nodes"])
    joint_node_indices = []
    for idx, j in enumerate(joint_specs):
        node_idx = base_node_idx + idx
        joint_node_indices.append(node_idx)
        children = [
            base_node_idx + c_i
            for c_i, c_spec in enumerate(joint_specs)
            if c_spec["parent"] == idx
        ]
        node_obj = {"name": j["name"], "translation": j["t"]}
        if children:
            node_obj["children"] = children
        gltf["nodes"].append(node_obj)

    gltf["skins"] = [
        {
            "name": "CapriArmature",
            "inverseBindMatrices": ibm_acc,
            "joints": joint_node_indices,
            "skeleton": joint_node_indices[0],
        }
    ]

    scene_idx = gltf.get("scene", 0)
    gltf["scenes"][scene_idx]["nodes"].append(joint_node_indices[0])
    for node in gltf["nodes"][:base_node_idx]:
        if "mesh" in node:
            node["skin"] = 0

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            v = read_accessor(prim["attributes"]["POSITION"])
            n_verts = len(v)
            rel_y = (v[:, 1] - y0) / max(h, 1e-5)
            rel_x = (v[:, 0] - cx) / max(w * 0.5, 1e-5)

            raw_w = np.zeros((n_verts, len(joint_specs)), dtype=np.float32)
            leg_mask = np.clip((0.42 - rel_y) / 0.14, 0.0, 1.0)
            left_mask = 1.0 / (1.0 + np.exp(rel_x * 8.0))
            right_mask = 1.0 - left_mask

            raw_w[:, 6] = leg_mask * left_mask
            raw_w[:, 7] = leg_mask * right_mask
            raw_w[:, 1] = np.exp(-((rel_y - 0.45) / 0.16) ** 2) * 0.65
            raw_w[:, 2] = np.exp(-((rel_y - 0.62) / 0.16) ** 2)
            raw_w[:, 3] = np.clip((rel_y - 0.68) / 0.14, 0.0, 1.0)

            arm_y_band = np.exp(-((rel_y - 0.54) / 0.22) ** 2)
            raw_w[:, 4] = arm_y_band * np.clip((-rel_x - 0.35) / 0.35, 0.0, 1.0) * 1.6
            raw_w[:, 5] = arm_y_band * np.clip((rel_x - 0.35) / 0.35, 0.0, 1.0) * 1.6

            row_sums = raw_w.sum(axis=1, keepdims=True)
            raw_w[(row_sums < 1e-5).squeeze(-1), 2] = 1.0

            top4_idx = np.argsort(-raw_w, axis=1)[:, :4].astype(np.uint8)
            top4_w = np.take_along_axis(raw_w, top4_idx, axis=1)
            top4_w /= np.maximum(top4_w.sum(axis=1, keepdims=True), 1e-6)

            j_bv = append_buffer_view(top4_idx, target=34962)
            w_bv = append_buffer_view(top4_w.astype(np.float32), target=34962)
            prim["attributes"]["JOINTS_0"] = append_accessor(j_bv, 5121, n_verts, "VEC4")
            prim["attributes"]["WEIGHTS_0"] = append_accessor(w_bv, 5126, n_verts, "VEC4")

    def build_clip(name: str, duration: float, steps: int, sampler_fn) -> dict:
        times = np.linspace(0.0, duration, steps, dtype=np.float32)
        t_bv = append_buffer_view(times)
        t_acc = append_accessor(t_bv, 5126, steps, "SCALAR", [0.0], [duration])
        samplers, channels = [], []

        for j_local_idx, j_spec in enumerate(joint_specs):
            node_idx = joint_node_indices[j_local_idx]
            base_t = np.array(j_spec["t"], dtype=np.float32)
            t_keys, r_keys = sampler_fn(j_local_idx, times, base_t)

            if t_keys is not None:
                v_bv = append_buffer_view(t_keys.astype(np.float32))
                v_acc = append_accessor(v_bv, 5126, steps, "VEC3")
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
                channels.append(
                    {"sampler": len(samplers) - 1, "target": {"node": node_idx, "path": "translation"}}
                )

            if r_keys is not None:
                q_bv = append_buffer_view(r_keys.astype(np.float32))
                q_acc = append_accessor(q_bv, 5126, steps, "VEC4")
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": q_acc})
                channels.append(
                    {"sampler": len(samplers) - 1, "target": {"node": node_idx, "path": "rotation"}}
                )

        return {"name": name, "samplers": samplers, "channels": channels}

    def idle_sampler(j_idx: int, times: np.ndarray, base_t: np.ndarray):
        phase = 2.0 * math.pi * (times / 2.4)
        if j_idx == 1:
            t = np.tile(base_t, (len(times), 1))
            t[:, 1] += np.sin(phase) * (0.012 * h)
            r = np.array([_quat_from_euler(0.0, math.sin(p) * 0.03, 0.0) for p in phase])
            return t, r
        if j_idx == 2:
            return None, np.array(
                [_quat_from_euler(math.sin(p) * 0.045, 0.0, math.cos(p) * 0.02) for p in phase]
            )
        if j_idx == 3:
            return None, np.array(
                [_quat_from_euler(-math.sin(p) * 0.03, math.sin(p * 0.5) * 0.08, 0.0) for p in phase]
            )
        if j_idx == 4:
            return None, np.array(
                [_quat_from_euler(math.sin(p) * 0.04, 0.0, 0.06 + math.cos(p) * 0.03) for p in phase]
            )
        if j_idx == 5:
            return None, np.array(
                [_quat_from_euler(-math.sin(p) * 0.04, 0.0, -0.06 - math.cos(p) * 0.03) for p in phase]
            )
        return None, None

    def glitch_sampler(j_idx: int, times: np.ndarray, base_t: np.ndarray):
        rng = np.random.default_rng(seed=42 + j_idx)
        n = len(times)
        jitter_t = np.tile(base_t, (n, 1))
        jitter_r = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            if i in (0, n - 1):
                jitter_r[i] = [0.0, 0.0, 0.0, 1.0]
                continue
            burst = 1.0 if (i % 3 == 1 or i % 5 == 2) else 0.15
            if j_idx in (1, 2, 3):
                jitter_t[i, 0] += rng.uniform(-0.06, 0.06) * w * burst
                jitter_t[i, 2] += rng.uniform(-0.03, 0.03) * w * burst
            jitter_r[i] = _quat_from_euler(
                rng.uniform(-0.22, 0.22) * burst,
                rng.uniform(-0.28, 0.28) * burst,
                rng.uniform(-0.25, 0.25) * burst,
            )
        return jitter_t, jitter_r

    gltf["animations"] = [
        build_clip("Idle", 2.4, 25, idle_sampler),
        build_clip("Glitch", 0.55, 18, glitch_sampler),
    ]

    gltf["buffers"][0]["byteLength"] = len(bin_data)
    new_json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(new_json_bytes) % 4 != 0:
        new_json_bytes += b" "

    total_len = 12 + 8 + len(new_json_bytes) + 8 + len(bin_data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<II", len(new_json_bytes), 0x4E4F534A))
        f.write(new_json_bytes)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942))
        f.write(bin_data)


def prepare_assets() -> None:
    SOURCE_DIR.mkdir(exist_ok=True)
    TEXTURES_DIR.mkdir(exist_ok=True)
    rigged_glb = SOURCE_DIR / "capri_rigged.glb"
    if not rigged_glb.exists():
        for candidate in (SOURCE_DIR / "Untitled5blend.glb", BASE_DIR / "Untitled5blend.glb"):
            if candidate.exists():
                rig_glb(candidate, rigged_glb)
                break


SOURCE_DIR.mkdir(exist_ok=True)
TEXTURES_DIR.mkdir(exist_ok=True)


# == BRIDGE ==
class Bus(QObject):
    speak = Signal(str)  # backend thread -> Capri's speech bubble
    glitch = Signal(int)  # backend thread -> glitch2 duration in ms


BUS = Bus()

# == APP ==
app = FastAPI(title="Capri Meet & Join")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# == SCHEMAS ==
Matrix = List[List[int]]


class MatrixPair(BaseModel):
    matrix_a: Matrix
    matrix_b: Matrix

    @field_validator("matrix_a", "matrix_b")
    @classmethod
    def check_boolean_rectangle(cls, m: Matrix) -> Matrix:
        if not m or not m[0]:
            raise ValueError("Each matrix needs at least one row and one column.")
        if any(len(row) != len(m[0]) for row in m):
            raise ValueError("All rows in a matrix must have the same length.")
        if any(v not in (0, 1) for row in m for v in row):
            raise ValueError("Matrix entries must be 0 or 1.")
        return m

    @model_validator(mode="after")
    def check_same_shape(self) -> "MatrixPair":
        shape_a = (len(self.matrix_a), len(self.matrix_a[0]))
        shape_b = (len(self.matrix_b), len(self.matrix_b[0]))
        if shape_a != shape_b:
            raise ValueError(
                f"Matrix A is {shape_a[0]}x{shape_a[1]} but Matrix B is "
                f"{shape_b[0]}x{shape_b[1]}. Both must have the same dimensions."
            )
        return self


# == ROUTES ==
@app.post("/calculate")
def calculate(pair: MatrixPair) -> dict:
    a = np.array(pair.matrix_a, dtype=bool)
    b = np.array(pair.matrix_b, dtype=bool)
    meet, join = np.logical_and(a, b), np.logical_or(a, b)  # A ∧ B, A ∨ B
    BUS.glitch.emit(750)
    BUS.speak.emit(
        f"Done. Meet lit {int(meet.sum())} of {meet.size} cells, Join lit {int(join.sum())}."
    )
    return {
        "rows": a.shape[0],
        "cols": a.shape[1],
        "meet": meet.astype(int).tolist(),
        "join": join.astype(int).tolist(),
    }


# == STATIC FILES ==
@app.get("/")
def matrix_tool() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/hud")
def hud() -> FileResponse:
    return FileResponse(BASE_DIR / "hud.html")


app.mount("/source", StaticFiles(directory=SOURCE_DIR), name="source")
app.mount("/textures", StaticFiles(directory=TEXTURES_DIR), name="textures")


# == CAPRI WINDOW ==
class Capri(QWebEngineView):
    def __init__(self) -> None:
        super().__init__()
        self.tool = None  # matrix tool window, created on demand
        self.hopping = False  # True while executing a glitch-teleport
        self.idle = 150  # ticks until next glitch-teleport
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.page().setBackgroundColor(QColor(0, 0, 0, 0))
        self.resize(*SIZE)
        geo = QApplication.primaryScreen().availableGeometry()
        self.move(geo.right() - SIZE[0] - 40, geo.bottom() - SIZE[1])
        self.loadFinished.connect(
            lambda _: self.say("Capri online. Right-click me for the matrix tool.")
        )
        self.load(QUrl(f"{URL}/hud"))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    def say(self, text: str) -> None:
        self.page().runJavaScript(f"say({json.dumps(text)})")

    def glitch2(self, duration_ms: int = 650) -> None:
        self.page().runJavaScript(f"glitch2({int(duration_ms)})")

    def glitch_teleport(self, dest: QPoint | None = None) -> None:
        if self.hopping:
            return
        self.hopping = True
        geo = self.screen().availableGeometry()
        if dest is None:
            dest = QPoint(
                random.randint(geo.left(), geo.right() - SIZE[0]),
                random.randint(geo.top(), geo.bottom() - SIZE[1]),
            )

        # Phase 1: Glitch-out & collapse at current spot
        self.page().runJavaScript("glitchWarp('out', 260)")

        def arrive() -> None:
            # Phase 2: Instantaneous jump to new coordinates & glitch-in
            self.move(dest)
            self.page().runJavaScript("glitchWarp('in', 320)")

            def finish() -> None:
                self.hopping = False
                self.idle = random.randint(200, 440)
                if random.random() < 0.6:
                    self.say(random.choice(LINES))

            QTimer.singleShot(320, finish)

        QTimer.singleShot(260, arrive)

    def tick(self) -> None:
        if self.hopping:
            return
        self.idle -= 1
        if self.idle == 95 and random.random() < 0.35:
            self.glitch2(450)
        if self.idle <= 0:
            self.glitch_teleport()

    def open_tool(self) -> None:
        if self.tool is None:
            self.tool = QWebEngineView()
            self.tool.setWindowTitle("Capri Meet & Join")
            self.tool.resize(1100, 720)
            self.tool.load(QUrl(f"{URL}/"))
        self.tool.show()
        self.tool.raise_()

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        menu.addAction("Open matrix tool", self.open_tool)
        menu.addAction("Glitch-hop now", self.glitch_teleport)
        menu.addAction("Trigger Glitch2", lambda: self.glitch2(750))
        menu.addAction("Say something", lambda: self.say(random.choice(LINES)))
        menu.addAction("Quit", QApplication.quit)
        menu.exec(event.globalPos())


# == STARTUP ==
def start_server() -> None:
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):  # wait up to 5 s for the port to open
        try:
            socket.create_connection((HOST, PORT), timeout=0.1).close()
            return
        except OSError:
            time.sleep(0.1)


def main() -> None:
    prepare_assets()
    start_server()
    qt = QApplication(sys.argv)
    capri = Capri()
    BUS.speak.connect(capri.say)
    BUS.glitch.connect(capri.glitch2)
    capri.show()
    sys.exit(qt.exec())


if __name__ == "__main__":
    main()