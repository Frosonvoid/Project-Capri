import json
import math
import shutil
import struct
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SRC_CANDIDATES = [BASE_DIR / "source" / "Untitled5blend.glb", BASE_DIR / "Untitled5blend.glb"]
OUT_GLB = BASE_DIR / "source" / "capri_rigged.glb"


def quat_from_euler(rx: float, ry: float, rz: float) -> list[float]:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return [
        float(sx * cy * cz - cx * sy * sz),
        float(cx * sy * cz + sx * cy * sz),
        float(cx * cy * sz - sx * sy * cz),
        float(cx * cy * cz + sx * sy * sz),
    ]


def align4(buf: bytearray) -> None:
    while len(buf) % 4 != 0:
        buf.append(0)


def rig_glb(src_path: Path, out_path: Path) -> None:
    raw = src_path.read_bytes()
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        raise ValueError("Input file is not a valid glTF 2.0 binary (.glb).")

    json_len, json_type = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_chunk_offset = 20 + json_len
    bin_len, _ = struct.unpack("<II", raw[bin_chunk_offset : bin_chunk_offset + 8])
    bin_data = bytearray(raw[bin_chunk_offset + 8 : bin_chunk_offset + 8 + bin_len])
    align4(bin_data)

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
        align4(bin_data)
        byte_offset = len(bin_data)
        raw_bytes = np.ascontiguousarray(arr).tobytes()
        bin_data.extend(raw_bytes)
        align4(bin_data)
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

    # Gather all mesh vertices to determine anatomical proportions
    all_positions = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            all_positions.append(read_accessor(prim["attributes"]["POSITION"]))
    pts = np.vstack(all_positions)
    min_xyz, max_xyz = pts.min(axis=0), pts.max(axis=0)
    cx = float((min_xyz[0] + max_xyz[0]) * 0.5)
    cz = float((min_xyz[2] + max_xyz[2]) * 0.5)
    y0, y1 = float(min_xyz[1]), float(max_xyz[1])
    h = y1 - y0
    w = float(max_xyz[0] - min_xyz[0])

    # 8-bone skeleton hierarchy (local translations relative to parent)
    # 0: Root, 1: Hips, 2: Spine, 3: Head, 4: Arm_L, 5: Arm_R, 6: Leg_L, 7: Leg_R
    hip_y = y0 + 0.38 * h
    spine_dy = 0.24 * h
    head_dy = 0.22 * h
    shoulder_dx = 0.22 * w
    shoulder_dy = 0.16 * h
    hip_dx = 0.12 * w

    joint_specs = [
        {"name": "Root", "parent": -1, "t": [cx, y0, cz]},
        {"name": "Hips", "parent": 0, "t": [0.0, hip_y - y0, 0.0]},
        {"name": "Spine", "parent": 1, "t": [0.0, spine_dy, 0.0]},
        {"name": "Head", "parent": 2, "t": [0.0, head_dy, 0.0]},
        {"name": "Arm_L", "parent": 2, "t": [-shoulder_dx, shoulder_dy, 0.0]},
        {"name": "Arm_R", "parent": 2, "t": [shoulder_dx, shoulder_dy, 0.0]},
        {"name": "Leg_L", "parent": 1, "t": [-hip_dx, 0.0, 0.0]},
        {"name": "Leg_R", "parent": 1, "t": [hip_dx, 0.0, 0.0]},
    ]

    # Compute world rest positions and inverse bind matrices (column-major 4x4)
    world_pos = np.zeros((len(joint_specs), 3), dtype=np.float32)
    ibm = np.zeros((len(joint_specs), 4, 4), dtype=np.float32)
    for idx, j in enumerate(joint_specs):
        p = j["parent"]
        local_t = np.array(j["t"], dtype=np.float32)
        world_pos[idx] = local_t if p < 0 else world_pos[p] + local_t
        m = np.eye(4, dtype=np.float32)
        # glTF MAT4 is stored column-major; translation sits in row 3 of C-order array
        m[3, :3] = -world_pos[idx]
        ibm[idx] = m

    ibm_bv = append_buffer_view(ibm.reshape(-1, 16))
    ibm_acc = append_accessor(ibm_bv, 5126, len(joint_specs), "MAT4")

    # Append joint nodes to glTF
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

    # Attach skin and root joint to the active scene
    scene_idx = gltf.get("scene", 0)
    gltf["scenes"][scene_idx]["nodes"].append(joint_node_indices[0])
    for node in gltf["nodes"][:base_node_idx]:
        if "mesh" in node:
            node["skin"] = 0

    # Compute anatomical skinning weights for every primitive
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            v = read_accessor(prim["attributes"]["POSITION"])
            n_verts = len(v)
            rel_y = (v[:, 1] - y0) / max(h, 1e-5)
            rel_x = (v[:, 0] - cx) / max(w * 0.5, 1e-5)

            raw_w = np.zeros((n_verts, len(joint_specs)), dtype=np.float32)
            # Soft Gaussian/region weights per body part
            # 1: Hips, 2: Spine, 3: Head, 4: Arm_L, 5: Arm_R, 6: Leg_L, 7: Leg_R
            leg_mask = np.clip((0.42 - rel_y) / 0.14, 0.0, 1.0)
            left_mask = 1.0 / (1.0 + np.exp(rel_x * 8.0))
            right_mask = 1.0 - left_mask

            raw_w[:, 6] = leg_mask * left_mask
            raw_w[:, 7] = leg_mask * right_mask

            torso_band = np.exp(-((rel_y - 0.45) / 0.16) ** 2)
            raw_w[:, 1] = torso_band * 0.65
            raw_w[:, 2] = np.exp(-((rel_y - 0.62) / 0.16) ** 2)

            head_mask = np.clip((rel_y - 0.68) / 0.14, 0.0, 1.0)
            raw_w[:, 3] = head_mask

            arm_y_band = np.exp(-((rel_y - 0.54) / 0.22) ** 2)
            arm_l_x = np.clip((-rel_x - 0.35) / 0.35, 0.0, 1.0)
            arm_r_x = np.clip((rel_x - 0.35) / 0.35, 0.0, 1.0)
            raw_w[:, 4] = arm_y_band * arm_l_x * 1.6
            raw_w[:, 5] = arm_y_band * arm_r_x * 1.6

            # Fallback to Spine if any vertex has near-zero weight
            row_sums = raw_w.sum(axis=1, keepdims=True)
            zero_rows = (row_sums < 1e-5).squeeze(-1)
            raw_w[zero_rows, 2] = 1.0

            # Keep top 4 influences per vertex and normalize
            top4_idx = np.argsort(-raw_w, axis=1)[:, :4].astype(np.uint8)
            top4_w = np.take_along_axis(raw_w, top4_idx, axis=1)
            top4_w /= np.maximum(top4_w.sum(axis=1, keepdims=True), 1e-6)

            j_bv = append_buffer_view(top4_idx, target=34962)
            w_bv = append_buffer_view(top4_w.astype(np.float32), target=34962)
            prim["attributes"]["JOINTS_0"] = append_accessor(j_bv, 5121, n_verts, "VEC4")
            prim["attributes"]["WEIGHTS_0"] = append_accessor(w_bv, 5126, n_verts, "VEC4")

    # Helper to build an animation clip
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
                s_idx = len(samplers)
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
                channels.append({"sampler": s_idx, "target": {"node": node_idx, "path": "translation"}})

            if r_keys is not None:
                q_bv = append_buffer_view(r_keys.astype(np.float32))
                q_acc = append_accessor(q_bv, 5126, steps, "VEC4")
                s_idx = len(samplers)
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": q_acc})
                channels.append({"sampler": s_idx, "target": {"node": node_idx, "path": "rotation"}})

        return {"name": name, "samplers": samplers, "channels": channels}

    # 1) IDLE CLIP: breathing chest, subtle head scan, relaxed arm sway
    def idle_sampler(j_idx: int, times: np.ndarray, base_t: np.ndarray):
        phase = 2.0 * math.pi * (times / 2.4)
        if j_idx == 1:  # Hips subtle vertical settle
            t = np.tile(base_t, (len(times), 1))
            t[:, 1] += np.sin(phase) * (0.012 * h)
            r = np.array([quat_from_euler(0.0, math.sin(p) * 0.03, 0.0) for p in phase])
            return t, r
        if j_idx == 2:  # Spine breathing pitch
            r = np.array([quat_from_euler(math.sin(p) * 0.045, 0.0, math.cos(p) * 0.02) for p in phase])
            return None, r
        if j_idx == 3:  # Head gentle look
            r = np.array([quat_from_euler(-math.sin(p) * 0.03, math.sin(p * 0.5) * 0.08, 0.0) for p in phase])
            return None, r
        if j_idx == 4:  # Arm_L
            r = np.array([quat_from_euler(math.sin(p) * 0.04, 0.0, 0.06 + math.cos(p) * 0.03) for p in phase])
            return None, r
        if j_idx == 5:  # Arm_R
            r = np.array([quat_from_euler(-math.sin(p) * 0.04, 0.0, -0.06 - math.cos(p) * 0.03) for p in phase])
            return None, r
        return None, None

    # 2) WALK CLIP: opposite arm/leg swing, hip bounce, torso counter-twist
    def walk_sampler(j_idx: int, times: np.ndarray, base_t: np.ndarray):
        phase = 2.0 * math.pi * (times / 0.9)
        if j_idx == 1:  # Hips double-frequency vertical bounce + roll
            t = np.tile(base_t, (len(times), 1))
            t[:, 1] += np.abs(np.sin(phase)) * (0.035 * h)
            r = np.array([quat_from_euler(0.04, math.sin(p) * 0.12, math.cos(p) * 0.05) for p in phase])
            return t, r
        if j_idx == 2:  # Spine counter-rotation
            r = np.array([quat_from_euler(0.05, -math.sin(p) * 0.10, -math.cos(p) * 0.04) for p in phase])
            return None, r
        if j_idx == 3:  # Head stabilization
            r = np.array([quat_from_euler(-0.04, math.sin(p) * 0.04, 0.0) for p in phase])
            return None, r
        if j_idx == 4:  # Arm_L (swings opposite Leg_L)
            r = np.array([quat_from_euler(-math.sin(p) * 0.42, 0.0, 0.08) for p in phase])
            return None, r
        if j_idx == 5:  # Arm_R (swings opposite Leg_R)
            r = np.array([quat_from_euler(math.sin(p) * 0.42, 0.0, -0.08) for p in phase])
            return None, r
        if j_idx == 6:  # Leg_L
            r = np.array([quat_from_euler(math.sin(p) * 0.48, 0.0, 0.0) for p in phase])
            return None, r
        if j_idx == 7:  # Leg_R
            r = np.array([quat_from_euler(-math.sin(p) * 0.48, 0.0, 0.0) for p in phase])
            return None, r
        return None, None

    # 3) GLITCH CLIP: high-frequency cyberpunk twitch & horizontal micro-shears
    def glitch_sampler(j_idx: int, times: np.ndarray, base_t: np.ndarray):
        rng = np.random.default_rng(seed=42 + j_idx)
        n = len(times)
        # Snap back to rest on frame 0 and last frame for clean blending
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
            rx = rng.uniform(-0.22, 0.22) * burst
            ry = rng.uniform(-0.28, 0.28) * burst
            rz = rng.uniform(-0.25, 0.25) * burst
            jitter_r[i] = quat_from_euler(rx, ry, rz)
        return jitter_t, jitter_r

    gltf["animations"] = [
        build_clip("Idle", 2.4, 25, idle_sampler),
        build_clip("Walk", 0.9, 25, walk_sampler),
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

    print(f"Rigged GLB saved to: {out_path} ({total_len:,} bytes)")
    print("Animations baked:", [a["name"] for a in gltf["animations"]])


if __name__ == "__main__":
    src = next((p for p in SRC_CANDIDATES if p.exists()), None)
    if src is None:
        raise FileNotFoundError("Could not find Untitled5blend.glb in ./source/ or ./")
    rig_glb(src, OUT_GLB)