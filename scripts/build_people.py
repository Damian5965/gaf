import json, math, os, struct
from collections import defaultdict
import numpy as np

SRC_DIR = '/tmp/extracted/people'
NAMES_PATH = '/tmp/people_names.json'
OUT_GLB = '/home/user/gaf/public/models/people.glb'
OUT_MANIFEST = '/home/user/gaf/public/models/people_manifest.json'

with open(os.path.join(SRC_DIR, 'model.gltf'), 'r') as f:
    pg = json.load(f)
with open(os.path.join(SRC_DIR, 'model.bin'), 'rb') as f:
    pbin = f.read()
with open(NAMES_PATH, 'r') as f:
    names_list = json.load(f)

accs = pg['accessors']

def read_acc(idx):
    acc = accs[idx]
    bv = pg['bufferViews'][acc['bufferView']]
    off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    tmap = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
    cmap = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
    nc = cmap[acc['type']]
    dt = np.dtype(tmap[acc['componentType']])
    cnt = acc['count']
    stride = bv.get('byteStride', dt.itemsize * nc)
    if stride == dt.itemsize * nc:
        arr = np.frombuffer(pbin, dtype=dt, count=cnt * nc, offset=off).reshape(cnt, nc).copy()
    else:
        arr = np.zeros((cnt, nc), dtype=dt)
        for i in range(cnt):
            arr[i] = np.frombuffer(pbin, dtype=dt, count=nc, offset=off + i * stride)
    return arr

# ==============================================================================
# 1. CANONICAL 21-BONE HUMANOID SKELETON (Y-up, +Z forward, +X left, identity rest rot)
# ==============================================================================
BONES = [
    # (name, parent_idx, world_pos)
    ('Hips',        -1, ( 0.000, 0.900,  0.000)), # 0
    ('Spine',        0, ( 0.000, 1.040,  0.000)), # 1
    ('Chest',        1, ( 0.000, 1.240, -0.010)), # 2
    ('Neck',         2, ( 0.000, 1.480, -0.005)), # 3
    ('Head',         3, ( 0.000, 1.560,  0.000)), # 4
    ('Shoulder_L',   2, ( 0.110, 1.408, -0.020)), # 5
    ('UpperArm_L',   5, ( 0.200, 1.408, -0.020)), # 6
    ('LowerArm_L',   6, ( 0.480, 1.408, -0.020)), # 7
    ('Hand_L',       7, ( 0.750, 1.408, -0.020)), # 8
    ('Shoulder_R',   2, (-0.110, 1.408, -0.020)), # 9
    ('UpperArm_R',   9, (-0.200, 1.408, -0.020)), # 10
    ('LowerArm_R',  10, (-0.480, 1.408, -0.020)), # 11
    ('Hand_R',      11, (-0.750, 1.408, -0.020)), # 12
    ('UpperLeg_L',   0, ( 0.108, 0.870,  0.005)), # 13
    ('LowerLeg_L',  13, ( 0.108, 0.460,  0.010)), # 14
    ('Foot_L',      14, ( 0.108, 0.080,  0.000)), # 15
    ('Toe_L',       15, ( 0.108, 0.020,  0.130)), # 16
    ('UpperLeg_R',   0, (-0.108, 0.870,  0.005)), # 17
    ('LowerLeg_R',  17, (-0.108, 0.460,  0.010)), # 18
    ('Foot_R',      18, (-0.108, 0.080,  0.000)), # 19
    ('Toe_R',       19, (-0.108, 0.020,  0.130)), # 20
]
BONE_IDX = {b[0]: i for i, b in enumerate(BONES)}
BONE_POS = np.array([b[2] for b in BONES], dtype=np.float32)
NUM_BONES = len(BONES)

# ==============================================================================
# 2. SKINNING (Analytical anatomical weighting for canonical T-pose low-poly adults)
# ==============================================================================
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def compute_weights(verts):
    """Return (joints uint8 [N,4], weights uint8 [N,4] summing to 255)."""
    n = len(verts)
    x = verts[:, 0]
    y = verts[:, 1]
    z = verts[:, 2]
    ax = np.abs(x)

    # Detect torso half-width per character (handles slender vs large/sumo/astronaut)
    waist_mask = (y > 0.96) & (y < 1.24) & (ax < 0.30)
    if np.any(waist_mask):
        torso_w = float(np.clip(np.percentile(ax[waist_mask], 98) + 0.015, 0.175, 0.245))
    else:
        torso_w = 0.20

    W = np.zeros((n, NUM_BONES), dtype=np.float32)

    # Vertical chain (legs -> hips -> spine -> chest -> neck -> head)
    # 1) Leg side blend (narrow 3.5cm around x=0 so separate legs are 100% crisp, skirts/capes stay smooth)
    w_left_side = smoothstep(-0.032, 0.032, x)
    w_right_side = 1.0 - w_left_side

    # Toe / Foot / LowerLeg / UpperLeg along Y
    t_toe = smoothstep(0.11, 0.04, y) * smoothstep(0.08, 0.15, z)
    t_foot = smoothstep(0.13, 0.06, y) * (1.0 - t_toe)
    t_knee = smoothstep(0.40, 0.52, y)  # 0 below knee, 1 above knee
    t_hip_leg = smoothstep(0.76, 0.94, y)  # 0 leg, 1 pelvis/hips

    leg_total = 1.0 - t_hip_leg
    lower_leg = leg_total * (1.0 - t_knee) * (1.0 - t_foot - t_toe)
    upper_leg = leg_total * t_knee

    # Slight extra Hips weight for skirts/capes/butt at y in [0.76, 0.94]
    W[:, BONE_IDX['Toe_L']]      += t_toe * w_left_side
    W[:, BONE_IDX['Toe_R']]      += t_toe * w_right_side
    W[:, BONE_IDX['Foot_L']]     += t_foot * w_left_side
    W[:, BONE_IDX['Foot_R']]     += t_foot * w_right_side
    W[:, BONE_IDX['LowerLeg_L']] += lower_leg * w_left_side
    W[:, BONE_IDX['LowerLeg_R']] += lower_leg * w_right_side
    W[:, BONE_IDX['UpperLeg_L']] += upper_leg * w_left_side
    W[:, BONE_IDX['UpperLeg_R']] += upper_leg * w_right_side

    # 2) Torso & Head vertical partition (for torso_total = t_hip_leg)
    t_spine = smoothstep(0.95, 1.08, y)
    t_chest = smoothstep(1.13, 1.29, y)
    t_neck  = smoothstep(1.44, 1.51, y)
    t_head  = smoothstep(1.51, 1.58, y)

    w_hips  = t_hip_leg * (1.0 - t_spine)
    w_spine = t_hip_leg * t_spine * (1.0 - t_chest)
    w_chest = t_hip_leg * t_chest * (1.0 - t_neck)
    w_neck  = t_hip_leg * t_neck  * (1.0 - t_head)
    w_head  = t_hip_leg * t_head

    # 3) Arm region: ONLY inside arm vertical band [1.26, 1.53] (and |x| > torso_w - 0.03)
    arm_y_mask = smoothstep(1.25, 1.32, y) * smoothstep(1.54, 1.48, y)
    # Note: keep anything well above shoulder (hats, helmets, horns, cowboy brims, afros) strictly out of arm weights
    # and keep backpack/chest strictly out of arm weights via torso_w
    arm_x_mask = smoothstep(torso_w - 0.04, torso_w + 0.025, ax)
    # Further protect low hanging coats/backpacks near z < -0.15
    arm_z_mask = smoothstep(-0.20, -0.11, z)
    # Outer arm (|x| > 0.30) is 100% arm regardless of flared sleeves/cuffs (e.g. wizard robe down to y=1.19)
    outer_arm = smoothstep(0.28, 0.35, ax) * smoothstep(1.13, 1.21, y) * smoothstep(1.58, 1.50, y)
    arm_mask = np.clip(np.maximum(arm_y_mask * arm_x_mask * arm_z_mask, outer_arm), 0.0, 1.0)

    # Also fade tiny shoulder influence right inside the deltoid (torso_w-0.06 .. torso_w)
    is_left = (x >= 0.0).astype(np.float32)
    is_right = 1.0 - is_left

    t_sh  = 1.0 - smoothstep(torso_w - 0.01, torso_w + 0.07, ax)
    t_ua  = smoothstep(torso_w - 0.01, torso_w + 0.07, ax) * (1.0 - smoothstep(0.43, 0.53, ax))
    t_la  = smoothstep(0.43, 0.53, ax) * (1.0 - smoothstep(0.71, 0.78, ax))
    t_ha  = smoothstep(0.71, 0.78, ax)

    W[:, BONE_IDX['Shoulder_L']] += arm_mask * t_sh * is_left
    W[:, BONE_IDX['UpperArm_L']] += arm_mask * t_ua * is_left
    W[:, BONE_IDX['LowerArm_L']] += arm_mask * t_la * is_left
    W[:, BONE_IDX['Hand_L']]     += arm_mask * t_ha * is_left

    W[:, BONE_IDX['Shoulder_R']] += arm_mask * t_sh * is_right
    W[:, BONE_IDX['UpperArm_R']] += arm_mask * t_ua * is_right
    W[:, BONE_IDX['LowerArm_R']] += arm_mask * t_la * is_right
    W[:, BONE_IDX['Hand_R']]     += arm_mask * t_ha * is_right

    torso_keep = 1.0 - arm_mask
    W[:, BONE_IDX['Hips']]  += w_hips  * torso_keep
    W[:, BONE_IDX['Spine']] += w_spine * torso_keep
    W[:, BONE_IDX['Chest']] += w_chest * torso_keep
    W[:, BONE_IDX['Neck']]  += w_neck  * torso_keep
    W[:, BONE_IDX['Head']]  += w_head  * torso_keep

    # Normalize & pick top 4 influences
    top_idx = np.argsort(-W, axis=1)[:, :4].astype(np.uint8)
    top_w = np.take_along_axis(W, top_idx, axis=1)
    s = top_w.sum(axis=1, keepdims=True)
    # Fallback to Chest if zero
    zero = (s[:, 0] < 1e-6)
    if np.any(zero):
        top_idx[zero] = np.array([BONE_IDX['Chest'], 0, 0, 0], dtype=np.uint8)
        top_w[zero] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        s[zero] = 1.0
    top_w /= s
    qw = np.rint(top_w * 255.0).astype(np.int32)
    diff = 255 - qw.sum(axis=1)
    qw[:, 0] += diff
    qw = np.clip(qw, 0, 255).astype(np.uint8)
    return top_idx, qw

# ==============================================================================
# 3. QUATERNION & 2-BONE ANALYTICAL IK HELPERS (glTF xyzw quaternions!)
# ==============================================================================
def v_norm(v):
    v = np.asarray(v, dtype=np.float64)
    l = np.linalg.norm(v)
    return v / l if l > 1e-8 else np.array([0.0, 1.0, 0.0])

def q_id():
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

def q_norm(q):
    l = np.linalg.norm(q)
    return q / l if l > 1e-9 else q_id()

def q_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ], dtype=np.float64)

def q_rot_vec(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    v = np.asarray(v, dtype=np.float64)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)

def q_axis_angle(axis, angle):
    a = v_norm(axis)
    h = 0.5 * angle
    s = math.sin(h)
    return np.array([a[0]*s, a[1]*s, a[2]*s, math.cos(h)], dtype=np.float64)

def q_euler_yxz(rx=0.0, ry=0.0, rz=0.0):
    """Intrinsic YXZ = Ry * Rx * Rz (in radians)."""
    qy = q_axis_angle((0, 1, 0), ry)
    qx = q_axis_angle((1, 0, 0), rx)
    qz = q_axis_angle((0, 0, 1), rz)
    return q_norm(q_mul(q_mul(qy, qx), qz))

def mat3_to_q(M):
    """3x3 proper rotation matrix (columns = transformed basis) -> xyzw quat."""
    t = M[0,0] + M[1,1] + M[2,2]
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (M[2,1] - M[1,2]) / s
        y = (M[0,2] - M[2,0]) / s
        z = (M[1,0] - M[0,1]) / s
    elif M[0,0] > M[1,1] and M[0,0] > M[2,2]:
        s = math.sqrt(1.0 + M[0,0] - M[1,1] - M[2,2]) * 2.0
        w = (M[2,1] - M[1,2]) / s
        x = 0.25 * s
        y = (M[0,1] + M[1,0]) / s
        z = (M[0,2] + M[2,0]) / s
    elif M[1,1] > M[2,2]:
        s = math.sqrt(1.0 + M[1,1] - M[0,0] - M[2,2]) * 2.0
        w = (M[0,2] - M[2,0]) / s
        x = (M[0,1] + M[1,0]) / s
        y = 0.25 * s
        z = (M[1,2] + M[2,1]) / s
    else:
        s = math.sqrt(1.0 + M[2,2] - M[0,0] - M[1,1]) * 2.0
        w = (M[1,0] - M[0,1]) / s
        x = (M[0,2] + M[2,0]) / s
        y = (M[1,2] + M[2,1]) / s
        z = 0.25 * s
    return q_norm(np.array([x, y, z, w], dtype=np.float64))

def basis_from_dir_pole(d, pole):
    u = v_norm(d)
    p = pole - u * np.dot(pole, u)
    if np.linalg.norm(p) < 1e-5:
        fb = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        p = fb - u * np.dot(fb, u)
    v = v_norm(p)
    w = np.cross(u, v)
    return np.column_stack([u, v, w])

def solve_2bone_ik(pA, pT, L1, L2, rest_dir, rest_pole, pole_world):
    """Returns (q1_world, q2_world, pB_world)."""
    pA = np.asarray(pA, dtype=np.float64)
    pT = np.asarray(pT, dtype=np.float64)
    pole = v_norm(pole_world)
    toT = pT - pA
    dist = np.linalg.norm(toT)
    min_d = abs(L1 - L2) + 0.015
    max_d = L1 + L2 - 0.004
    if dist < 1e-6:
        dirT = v_norm(rest_dir)
        dist = min_d
    else:
        dirT = toT / dist
        dist = float(np.clip(dist, min_d, max_d))

    cos_a = float(np.clip((L1*L1 + dist*dist - L2*L2) / (2.0 * L1 * dist), -1.0, 1.0))
    alpha = math.acos(cos_a)

    bend = pole - dirT * np.dot(pole, dirT)
    if np.linalg.norm(bend) < 1e-5:
        bend = rest_pole - dirT * np.dot(rest_pole, dirT)
        if np.linalg.norm(bend) < 1e-5:
            bend = np.array([0.0, 0.0, 1.0])
    bend = v_norm(bend)

    mid_dir = v_norm(dirT * math.cos(alpha) + bend * math.sin(alpha))
    pB = pA + mid_dir * L1
    pC = pA + dirT * dist
    low_dir = v_norm(pC - pB)

    M0 = basis_from_dir_pole(np.asarray(rest_dir, dtype=np.float64), np.asarray(rest_pole, dtype=np.float64))
    M1 = basis_from_dir_pole(mid_dir, bend)
    M2 = basis_from_dir_pole(low_dir, bend)
    q1 = mat3_to_q(M1 @ M0.T)
    q2 = mat3_to_q(M2 @ M0.T)
    return q1, q2, pB

# Precompute local bone offsets from parent
BONE_OFF = []
for i, (nm, par, pos) in enumerate(BONES):
    if par == -1:
        BONE_OFF.append(np.array(pos, dtype=np.float64))
    else:
        BONE_OFF.append(np.array(pos, dtype=np.float64) - np.array(BONES[par][2], dtype=np.float64))

L_THIGH = float(np.linalg.norm(BONE_OFF[BONE_IDX['LowerLeg_L']]))
L_SHIN  = float(np.linalg.norm(BONE_OFF[BONE_IDX['Foot_L']]))
L_UARM  = float(np.linalg.norm(BONE_OFF[BONE_IDX['LowerArm_L']]))
L_LARM  = float(np.linalg.norm(BONE_OFF[BONE_IDX['Hand_L']]))

def eval_fk(hips_pos, local_rots):
    wp = [None] * NUM_BONES
    wq = [None] * NUM_BONES
    for i, (_, par, _) in enumerate(BONES):
        if par == -1:
            wp[i] = np.asarray(hips_pos, dtype=np.float64)
            wq[i] = local_rots[i]
        else:
            wp[i] = wp[par] + q_rot_vec(wq[par], BONE_OFF[i])
            wq[i] = q_norm(q_mul(wq[par], local_rots[i]))
    return wp, wq

def build_pose(
    hips_off=(0, 0, 0),
    hips_rot=(0, 0, 0),
    spine_rot=(0, 0, 0),
    chest_rot=(0, 0, 0),
    neck_rot=(0, 0, 0),
    head_rot=(0, 0, 0),
    sh_l_rot=(0, 0, 0),
    sh_r_rot=(0, 0, 0),
    foot_l=(0.11, 0.08, 0.0),
    foot_r=(-0.11, 0.08, 0.0),
    foot_l_pitch=0.0,
    foot_r_pitch=0.0,
    foot_l_yaw=0.05,
    foot_r_yaw=-0.05,
    toe_l_pitch=0.0,
    toe_r_pitch=0.0,
    knee_pole_l=(0.08, 0.05, 1.0),
    knee_pole_r=(-0.08, 0.05, 1.0),
    hand_l=(0.24, 0.88, 0.04),
    hand_r=(-0.24, 0.88, 0.04),
    elbow_pole_l=(0.55, -0.45, -0.75),
    elbow_pole_r=(-0.55, -0.45, -0.75),
    hand_l_space='world',  # 'world' | 'chest' | 'hips'
    hand_r_space='world',
    foot_space='world',    # 'world' | 'hips'
    hand_l_rot=(0, 0, 0),
    hand_r_rot=(0, 0, 0),
):
    hips_pos = BONE_POS[0].astype(np.float64) + np.asarray(hips_off, dtype=np.float64)
    lr = [q_id() for _ in range(NUM_BONES)]
    lr[BONE_IDX['Hips']]       = q_euler_yxz(*hips_rot)
    lr[BONE_IDX['Spine']]      = q_euler_yxz(*spine_rot)
    lr[BONE_IDX['Chest']]      = q_euler_yxz(*chest_rot)
    lr[BONE_IDX['Neck']]       = q_euler_yxz(*neck_rot)
    lr[BONE_IDX['Head']]       = q_euler_yxz(*head_rot)
    lr[BONE_IDX['Shoulder_L']] = q_euler_yxz(*sh_l_rot)
    lr[BONE_IDX['Shoulder_R']] = q_euler_yxz(*sh_r_rot)

    wp, wq = eval_fk(hips_pos, lr)

    def to_world(pt, space):
        p = np.asarray(pt, dtype=np.float64)
        if space == 'chest':
            ci = BONE_IDX['Chest']
            return wp[ci] + q_rot_vec(wq[ci], p)
        if space == 'hips':
            return wp[0] + q_rot_vec(wq[0], p)
        return p

    # Legs IK
    for side, fpt, fpitch, fyaw, tpitch, kpole in [
        ('L', foot_l, foot_l_pitch, foot_l_yaw, toe_l_pitch, knee_pole_l),
        ('R', foot_r, foot_r_pitch, foot_r_yaw, toe_r_pitch, knee_pole_r),
    ]:
        ul = BONE_IDX[f'UpperLeg_{side}']
        ll = BONE_IDX[f'LowerLeg_{side}']
        ft = BONE_IDX[f'Foot_{side}']
        to = BONE_IDX[f'Toe_{side}']
        ft_w = to_world(fpt, foot_space)
        kp_w = q_rot_vec(wq[0], kpole) if foot_space == 'hips' else np.asarray(kpole, dtype=np.float64)
        q1w, q2w, _ = solve_2bone_ik(wp[ul], ft_w, L_THIGH, L_SHIN, (0, -1, 0), (0, 0, 1), kp_w)
        lr[ul] = q_norm(q_mul(q_conj(wq[0]), q1w))
        lr[ll] = q_norm(q_mul(q_conj(q1w), q2w))
        # Foot world orientation (keeps sole level on ground + pitch/yaw)
        qf_w = q_mul(wq[0], q_euler_yxz(fpitch, fyaw, 0.0)) if foot_space == 'hips' else q_euler_yxz(fpitch, fyaw, 0.0)
        lr[ft] = q_norm(q_mul(q_conj(q2w), qf_w))
        lr[to] = q_euler_yxz(tpitch, 0.0, 0.0)

    # Arms IK
    for side, hpt, epole, hspace, hrot, rdir in [
        ('L', hand_l, elbow_pole_l, hand_l_space, hand_l_rot, ( 1, 0, 0)),
        ('R', hand_r, elbow_pole_r, hand_r_space, hand_r_rot, (-1, 0, 0)),
    ]:
        sh = BONE_IDX[f'Shoulder_{side}']
        ua = BONE_IDX[f'UpperArm_{side}']
        la = BONE_IDX[f'LowerArm_{side}']
        ha = BONE_IDX[f'Hand_{side}']
        hp_w = to_world(hpt, hspace)
        ep_w = q_rot_vec(wq[BONE_IDX['Chest']], epole) if hspace == 'chest' else (
               q_rot_vec(wq[0], epole) if hspace == 'hips' else np.asarray(epole, dtype=np.float64))
        q1w, q2w, _ = solve_2bone_ik(wp[ua], hp_w, L_UARM, L_LARM, rdir, (0, 0, -1), ep_w)
        lr[ua] = q_norm(q_mul(q_conj(wq[sh]), q1w))
        lr[la] = q_norm(q_mul(q_conj(q1w), q2w))
        lr[ha] = q_euler_yxz(*hrot)

    return hips_pos, lr

def lerp(a, b, t): return a + (b - a) * t
def vlerp(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(len(a)))
def sstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)
def ease_out(t):
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3

def eval_kf(kfs, u):
    """Piecewise smoothstep interpolation across sorted [(u0, val), ...]."""
    if u <= kfs[0][0]: return kfs[0][1]
    if u >= kfs[-1][0]: return kfs[-1][1]
    for i in range(len(kfs) - 1):
        u0, v0 = kfs[i]
        u1, v1 = kfs[i+1]
        if u0 <= u <= u1:
            t = sstep((u - u0) / max(1e-6, u1 - u0))
            if isinstance(v0, (tuple, list)):
                return vlerp(v0, v1, t)
            return lerp(v0, v1, t)
    return kfs[-1][1]

TAU = math.tau

# ==============================================================================
# 4. 15 EXPRESSIVE HUMANOID ANIMATIONS
# ==============================================================================
def anim_idle(u):
    b = math.sin(u * TAU)
    b2 = math.sin(u * TAU * 0.5) if False else math.cos(u * TAU)
    sway = math.sin(u * TAU) * 0.025
    return build_pose(
        hips_off=(sway, -0.015 + b * 0.008, 0.0),
        hips_rot=(0.0, -sway * 1.2, -sway * 1.4),
        spine_rot=(0.03 + b * 0.018, sway * 0.6, sway * 0.8),
        chest_rot=(0.02 + b * 0.02, sway * 0.6, sway * 0.5),
        head_rot=(-0.03 - b * 0.02, math.sin(u * TAU) * 0.14, 0.0),
        foot_l=(0.125, 0.08, 0.01),
        foot_r=(-0.125, 0.08, -0.01),
        hand_l=(0.275 + sway * 0.6, 0.87 + b * 0.012, 0.05 + b2 * 0.012),
        hand_r=(-0.275 + sway * 0.6, 0.87 + b * 0.012, 0.05 - b2 * 0.012),
        elbow_pole_l=(0.72, -0.42, -0.65),
        elbow_pole_r=(-0.72, -0.42, -0.65),
    )

def anim_idle_look(u):
    b = math.sin(u * TAU * 2.0)
    look = math.sin(u * TAU)
    return build_pose(
        hips_off=(look * 0.03, -0.02 + b * 0.007, 0.0),
        hips_rot=(0.0, look * 0.14, -look * 0.04),
        spine_rot=(0.02, look * 0.12, look * 0.02),
        chest_rot=(0.01 + b * 0.015, look * 0.14, look * 0.02),
        neck_rot=(0.0, look * 0.18, 0.0),
        head_rot=(0.04 * math.cos(u * TAU * 2.0), look * 0.42, look * 0.05),
        foot_l=(0.14, 0.08, 0.02),
        foot_r=(-0.13, 0.08, -0.02),
        hand_l=(0.25, 0.90 + b * 0.015, 0.06),
        hand_r=(-0.25, 1.02 + max(0, look) * 0.12, 0.18 + max(0, look) * 0.10),
        elbow_pole_r=(-0.6, -0.5, -0.6),
    )

def anim_idle_phone(u):
    b = math.sin(u * TAU)
    return build_pose(
        hips_off=(math.sin(u * TAU) * 0.015, -0.02, 0.0),
        spine_rot=(0.12 + b * 0.015, 0.0, 0.0),
        chest_rot=(0.14 + b * 0.015, 0.0, 0.0),
        neck_rot=(0.28, 0.0, 0.0),
        head_rot=(0.35 + b * 0.02, math.sin(u * TAU) * 0.05, 0.02),
        foot_l=(0.12, 0.08, 0.02),
        foot_r=(-0.12, 0.08, -0.02),
        hand_l=(0.06, -0.04, 0.30),
        hand_r=(-0.05, -0.02 + b * 0.01, 0.28),
        hand_l_space='chest',
        hand_r_space='chest',
        elbow_pole_l=(0.7, -0.7, -0.2),
        elbow_pole_r=(-0.7, -0.7, -0.2),
    )

def gait_cycle(u, stride=0.34, lift=0.10, hip_drop=0.035, bounce=0.035, lean=0.09,
               arm_z=0.22, arm_y=0.90, arm_lift=0.06, arm_x=0.26, twist=0.16,
               foot_x=0.115, sway=0.028, knee_out=0.06):
    # u in [0, 1): L foot swings forward at u=0.0..0.5, R at u=0.5..1.0
    ph_l = u * TAU
    ph_r = (u + 0.5) * TAU
    zl = math.sin(ph_l) * stride
    zr = math.sin(ph_r) * stride
    yl = 0.08 + max(0.0, math.cos(ph_l)) ** 1.2 * lift
    yr = 0.08 + max(0.0, math.cos(ph_r)) ** 1.2 * lift
    # Foot pitch: heel strike when reaching forward (cos decreasing near 0), toe push-off when behind
    pl = -math.sin(ph_l) * 0.28 + max(0.0, -math.cos(ph_l)) * 0.05
    pr = -math.sin(ph_r) * 0.28 + max(0.0, -math.cos(ph_r)) * 0.05
    # Double-frequency hip bounce: highest at mid-stance (cos(ph_l)=±1 -> u=0.0, 0.5? actually mid-stance of R when L peaks at u=0)
    hb = -hip_drop + math.cos(u * TAU * 2.0) * bounce
    hx = math.cos(ph_l) * sway
    hyaw = -math.sin(ph_l) * twist
    hroll = -math.cos(ph_l) * 0.06

    # Opposite arm swing
    az_l = -math.sin(ph_l) * arm_z
    az_r = -math.sin(ph_r) * arm_z
    ay_l = arm_y + abs(math.sin(ph_l)) * arm_lift
    ay_r = arm_y + abs(math.sin(ph_r)) * arm_lift

    return build_pose(
        hips_off=(hx, hb, 0.0),
        hips_rot=(lean * 0.35, hyaw, hroll),
        spine_rot=(lean * 0.40, -hyaw * 0.9, -hroll * 0.7),
        chest_rot=(lean * 0.35, -hyaw * 1.1, -hroll * 0.5),
        neck_rot=(-lean * 0.35, hyaw * 0.3, 0.0),
        head_rot=(-lean * 0.35, hyaw * 0.3, 0.0),
        foot_l=(foot_x, yl, zl),
        foot_r=(-foot_x, yr, zr),
        foot_l_pitch=pl,
        foot_r_pitch=pr,
        knee_pole_l=(knee_out, 0.05, 1.0),
        knee_pole_r=(-knee_out, 0.05, 1.0),
        hand_l=(arm_x, ay_l, 0.04 + az_l),
        hand_r=(-arm_x, ay_r, 0.04 + az_r),
        elbow_pole_l=(0.45, -0.45, -0.85),
        elbow_pole_r=(-0.45, -0.45, -0.85),
    )

def anim_walk(u):
    return gait_cycle(u, stride=0.33, lift=0.095, hip_drop=0.032, bounce=0.028, lean=0.09,
                      arm_z=0.22, arm_y=0.90, arm_lift=0.06, arm_x=0.26, twist=0.14)

def anim_walk_casual(u):
    return gait_cycle(u, stride=0.26, lift=0.075, hip_drop=0.025, bounce=0.022, lean=0.04,
                      arm_z=0.14, arm_y=0.87, arm_lift=0.03, arm_x=0.25, twist=0.10, sway=0.032)

def anim_startled(u):
    hop = eval_kf([(0.0, 0.0), (0.18, -0.06), (0.42, 0.22), (0.72, -0.10), (1.0, -0.05)], u)
    back = eval_kf([(0.0, 0.0), (0.35, -0.22), (0.75, -0.08), (1.0, 0.06)], u)
    fz = eval_kf([(0.0, 0.0), (0.45, 0.14), (1.0, 0.08)], u)
    fy = eval_kf([(0.0, 0.08), (0.42, 0.26), (0.70, 0.08), (1.0, 0.08)], u)
    hl = eval_kf([(0.0, (0.24, 0.88, 0.05)), (0.32, (0.34, 1.48, 0.30)), (0.75, (0.30, 1.38, 0.26)), (1.0, (0.28, 1.28, 0.22))], u)
    hr = eval_kf([(0.0, (-0.24, 0.88, 0.05)), (0.32, (-0.34, 1.48, 0.30)), (0.75, (-0.30, 1.38, 0.26)), (1.0, (-0.28, 1.28, 0.22))], u)
    return build_pose(
        hips_off=(0.0, hop, fz * -0.5),
        hips_rot=(back * 0.4, 0.0, 0.0),
        spine_rot=(back * 0.8, 0.0, 0.0),
        chest_rot=(back * 0.7, 0.0, 0.0),
        head_rot=(-back * 0.6, math.sin(u * math.pi) * 0.12, 0.0),
        foot_l=(0.15, fy, fz),
        foot_r=(-0.15, fy, -fz * 0.6),
        hand_l=hl,
        hand_r=hr,
        elbow_pole_l=(0.8, -0.6, -0.2),
        elbow_pole_r=(-0.8, -0.6, -0.2),
    )

def anim_cower(u):
    shiver = math.sin(u * TAU * 8.0) * 0.012
    breath = math.sin(u * TAU * 2.0) * 0.02
    return build_pose(
        hips_off=(shiver, -0.19 + breath, -0.04),
        hips_rot=(0.18, 0.0, shiver * 1.5),
        spine_rot=(0.24, 0.0, -shiver),
        chest_rot=(0.28 + breath, 0.0, 0.0),
        neck_rot=(0.15, 0.0, 0.0),
        head_rot=(-0.15, math.sin(u * TAU) * 0.22, 0.0),
        foot_l=(0.17, 0.08, 0.08),
        foot_r=(-0.17, 0.08, -0.08),
        knee_pole_l=(0.15, 0.0, 1.0),
        knee_pole_r=(-0.15, 0.0, 1.0),
        # Shielding head/chest nervously
        hand_l=(0.12 + shiver, 0.18, 0.28),
        hand_r=(-0.12 - shiver, 0.16, 0.26),
        hand_l_space='chest',
        hand_r_space='chest',
        elbow_pole_l=(0.85, -0.45, 0.3),
        elbow_pole_r=(-0.85, -0.45, 0.3),
    )

def anim_bitten_jump(u):
    """THE SIGNATURE BUTT-BITE REACTION!
    0.00-0.12: instant shock compression
    0.12-0.42: huge comedic rocket-jump straight into the air, knees tucked, back arched,
               head flung back yelling, BOTH HANDS SLAM ONTO OWN BUTT!
    0.42-0.72: descend while clutching butt
    0.72-1.00: land in comical hunched crouch rubbing butt & glancing back over shoulder!
    """
    hy = eval_kf([
        (0.00, 0.00), (0.10, -0.10), (0.34, 0.56), (0.50, 0.50),
        (0.72, -0.16), (0.86, -0.10), (1.00, -0.12)
    ], u)
    arch = eval_kf([
        (0.00, 0.0), (0.12, -0.35), (0.36, -0.52), (0.58, -0.10),
        (0.78, 0.32), (1.00, 0.26)
    ], u)
    head_p = eval_kf([
        (0.00, 0.0), (0.14, -0.55), (0.38, -0.62), (0.65, 0.10), (1.00, 0.10)
    ], u)
    head_y = eval_kf([(0.0, 0.0), (0.55, 0.0), (0.85, 0.72), (1.00, 0.55)], u)
    # Feet tuck up dynamically during jump!
    fly_l = eval_kf([
        (0.00, (0.13, 0.08, 0.00)),
        (0.10, (0.16, 0.08, -0.02)),
        (0.32, (0.20, 0.82, -0.12)),
        (0.50, (0.18, 0.70, 0.06)),
        (0.72, (0.18, 0.08, 0.05)),
        (1.00, (0.16, 0.08, 0.04)),
    ], u)
    fly_r = eval_kf([
        (0.00, (-0.13, 0.08, 0.00)),
        (0.10, (-0.16, 0.08, -0.02)),
        (0.36, (-0.20, 0.78, 0.08)),
        (0.52, (-0.18, 0.68, -0.08)),
        (0.72, (-0.18, 0.08, -0.04)),
        (1.00, (-0.16, 0.08, -0.04)),
    ], u)
    fpitch = eval_kf([(0.0, 0.0), (0.35, 0.65), (0.72, 0.0), (1.0, 0.0)], u)
    # Hands in HIPS space -> slam straight onto own butt (±0.11, -0.06, -0.17) and rub!
    rub = math.sin(u * TAU * 4.0) * 0.035 if u > 0.35 else 0.0
    hl = eval_kf([
        (0.00, ( 0.29, -0.02,  0.04)),
        (0.18, ( 0.36,  0.22, -0.10)),
        (0.36, ( 0.12, -0.01, -0.19)),
        (0.72, ( 0.11 + rub, -0.03, -0.19)),
        (1.00, ( 0.12 - rub, -0.02, -0.19)),
    ], u)
    hr = eval_kf([
        (0.00, (-0.29, -0.02,  0.04)),
        (0.18, (-0.36,  0.22, -0.10)),
        (0.36, (-0.12, -0.01, -0.19)),
        (0.72, (-0.11 - rub, -0.03, -0.19)),
        (1.00, (-0.12 + rub, -0.02, -0.19)),
    ], u)
    return build_pose(
        hips_off=(0.0, hy, 0.0),
        hips_rot=(arch * 0.35, head_y * 0.18, math.sin(u * TAU * 2.0) * 0.05),
        spine_rot=(arch * 0.55, head_y * 0.22, 0.0),
        chest_rot=(arch * 0.55, head_y * 0.28, 0.0),
        neck_rot=(head_p * 0.4, head_y * 0.35, 0.0),
        head_rot=(head_p * 0.6, head_y * 0.55, -head_y * 0.12),
        sh_l_rot=(0.0, 0.18, -0.15),
        sh_r_rot=(0.0, -0.18, 0.15),
        foot_l=fly_l,
        foot_r=fly_r,
        foot_l_pitch=fpitch,
        foot_r_pitch=fpitch,
        knee_pole_l=(0.25, 0.2, 1.0),
        knee_pole_r=(-0.25, 0.2, 1.0),
        hand_l=hl,
        hand_r=hr,
        hand_l_space='hips',
        hand_r_space='hips',
        elbow_pole_l=(0.95, 0.10, -0.65),
        elbow_pole_r=(-0.95, 0.10, -0.65),
    )

def anim_panic_run(u):
    """Frantic terrified sprint with arms flailing high overhead!"""
    ph_l = u * TAU
    ph_r = (u + 0.5) * TAU
    zl = math.sin(ph_l) * 0.46
    zr = math.sin(ph_r) * 0.46
    yl = 0.08 + max(0.0, math.cos(ph_l)) ** 1.0 * 0.26
    yr = 0.08 + max(0.0, math.cos(ph_r)) ** 1.0 * 0.26
    hb = -0.055 + math.cos(u * TAU * 2.0) * 0.065
    wave_l = math.sin(ph_l)
    wave_r = math.sin(ph_r)
    return build_pose(
        hips_off=(math.cos(ph_l) * 0.035, hb, 0.0),
        hips_rot=(0.14, -wave_l * 0.24, -math.cos(ph_l) * 0.09),
        spine_rot=(0.16, wave_l * 0.22, math.cos(ph_l) * 0.08),
        chest_rot=(0.14, wave_l * 0.26, math.cos(ph_l) * 0.06),
        head_rot=(-0.28, -wave_l * 0.18, 0.0),
        sh_l_rot=(0.0, 0.0, 0.28),
        sh_r_rot=(0.0, 0.0, -0.28),
        foot_l=(0.13, yl, zl),
        foot_r=(-0.13, yr, zr),
        foot_l_pitch=-wave_l * 0.55,
        foot_r_pitch=-wave_r * 0.55,
        # Arms flailing wildly above head in chest space!
        hand_l=(0.38 + wave_l * 0.16, 0.62 + wave_r * 0.12, 0.12 + wave_l * 0.14),
        hand_r=(-0.38 + wave_l * 0.16, 0.62 + wave_l * 0.12, 0.12 + wave_r * 0.14),
        hand_l_space='chest',
        hand_r_space='chest',
        elbow_pole_l=(0.95, 0.2, -0.3),
        elbow_pole_r=(-0.95, 0.2, -0.3),
    )

def anim_clutch_run(u):
    """Hilarious post-bite sprint: BOTH hands glued to butt, leaning sharply forward, glancing back!"""
    ph_l = u * TAU
    ph_r = (u + 0.5) * TAU
    zl = math.sin(ph_l) * 0.42
    zr = math.sin(ph_r) * 0.42
    yl = 0.08 + max(0.0, math.cos(ph_l)) * 0.22
    yr = 0.08 + max(0.0, math.cos(ph_r)) * 0.22
    hb = -0.10 + math.cos(u * TAU * 2.0) * 0.055
    waddle = math.cos(ph_l) * 0.055
    rub = math.sin(ph_l) * 0.025
    return build_pose(
        hips_off=(waddle, hb, 0.0),
        hips_rot=(0.12, -math.sin(ph_l) * 0.20, -waddle * 1.8),
        spine_rot=(0.24, 0.14 + math.sin(ph_l) * 0.14, waddle * 1.1),
        chest_rot=(0.22, 0.18 + math.sin(ph_l) * 0.12, 0.0),
        neck_rot=(-0.18, 0.35, 0.0),
        head_rot=(-0.22, 0.52 + math.sin(ph_l) * 0.08, -0.12),
        sh_l_rot=(0.0, 0.22, -0.18),
        sh_r_rot=(0.0, -0.22, 0.18),
        foot_l=(0.15, yl, zl),
        foot_r=(-0.15, yr, zr),
        foot_l_pitch=-math.sin(ph_l) * 0.48,
        foot_r_pitch=-math.sin(ph_r) * 0.48,
        knee_pole_l=(0.22, 0.05, 1.0),
        knee_pole_r=(-0.22, 0.05, 1.0),
        hand_l=( 0.12, -0.01 + rub, -0.19),
        hand_r=(-0.12, -0.01 - rub, -0.19),
        hand_l_space='hips',
        hand_r_space='hips',
        elbow_pole_l=(0.95, 0.05, -0.70),
        elbow_pole_r=(-0.95, 0.05, -0.70),
    )

def anim_chase_run(u):
    """Determined athletic police/SWAT sprint with crisp pumping elbows!"""
    return gait_cycle(u, stride=0.47, lift=0.24, hip_drop=0.06, bounce=0.06, lean=0.28,
                      arm_z=0.34, arm_y=1.10, arm_lift=0.14, arm_x=0.29, twist=0.24,
                      foot_x=0.115, sway=0.022, knee_out=0.04)

def anim_point_alert(u):
    """Police spots wolf: halts, leans forward, stabs right/left arm straight forward pointing!"""
    p = eval_kf([(0.0, 0.0), (0.25, 1.0), (0.72, 1.0), (1.0, 0.0)], u)
    jab = math.sin(u * TAU * 3.0) * 0.04 * p
    return build_pose(
        hips_off=(0.0, -0.06 * p, 0.0),
        hips_rot=(0.08 * p, -0.22 * p, 0.0),
        spine_rot=(0.12 * p, 0.12 * p, 0.0),
        chest_rot=(0.10 * p, 0.22 * p, 0.0),
        head_rot=(-0.15 * p, -0.08 * p, 0.0),
        foot_l=(0.14, 0.08, 0.16 * p),
        foot_r=(-0.14, 0.08, -0.14 * p),
        # Left arm points straight forward at the wolf
        hand_l=vlerp((0.24, 0.88, 0.04), (0.14, 1.44 + jab, 0.68), p),
        hand_r=vlerp((-0.24, 0.88, 0.04), (-0.30, 1.08, -0.04), p),
        elbow_pole_l=(0.6, -0.4, -0.2),
        elbow_pole_r=(-0.7, -0.4, -0.7),
    )

def anim_shoo_kick(u):
    """Angry kick/lunge swipe at the wolf."""
    k = eval_kf([(0.0, 0.0), (0.28, -0.45), (0.52, 1.0), (0.72, 0.35), (1.0, 0.0)], u)
    fr_z = eval_kf([(0.0, 0.0), (0.28, -0.34), (0.52, 0.56), (0.80, 0.08), (1.0, 0.0)], u)
    fr_y = eval_kf([(0.0, 0.08), (0.28, 0.24), (0.52, 0.44), (0.80, 0.08), (1.0, 0.08)], u)
    return build_pose(
        hips_off=(0.06 * abs(k), -0.04, 0.06 * max(0, k)),
        hips_rot=(-0.14 * max(0, k), 0.18 * k, -0.08 * max(0, k)),
        spine_rot=(0.10 - 0.12 * max(0, k), -0.22 * k, 0.0),
        chest_rot=(0.12 - 0.08 * max(0, k), -0.28 * k, 0.0),
        head_rot=(0.08, 0.18 * k, 0.0),
        foot_l=(0.12, 0.08, -0.04),
        foot_r=(-0.13, fr_y, fr_z),
        foot_r_pitch=0.4 * max(0, k),
        # Arms swing out for balance / shooing wave
        hand_l=(0.42, 1.18, 0.18 * k + 0.10),
        hand_r=(-0.40, 1.24, -0.22 * k + 0.12),
        elbow_pole_l=(0.8, -0.4, -0.5),
        elbow_pole_r=(-0.8, -0.4, -0.5),
    )

def anim_fall_down(u):
    """Comedic stumble & plop flat onto stomach/side-butt clutching rear."""
    hy = eval_kf([(0.0, 0.0), (0.25, 0.08), (0.58, -0.64), (0.76, -0.58), (1.0, -0.68)], u)
    pitch = eval_kf([(0.0, 0.0), (0.25, 0.35), (0.62, 1.22), (1.0, 1.32)], u)
    return build_pose(
        hips_off=(0.0, hy, 0.18 * sstep(u)),
        hips_rot=(pitch * 0.72, 0.18 * sstep(u), 0.25 * sstep(u)),
        spine_rot=(pitch * 0.20, 0.0, 0.0),
        chest_rot=(-0.15 * sstep(u), 0.0, 0.0),
        head_rot=(-0.45 * sstep(u), 0.35 * sstep(u), 0.0),
        foot_l=eval_kf([(0.0, (0.12, 0.08, 0.0)), (0.35, (0.18, 0.22, -0.35)), (1.0, (0.20, 0.10, -0.68))], u),
        foot_r=eval_kf([(0.0, (-0.12, 0.08, 0.0)), (0.35, (-0.18, 0.30, -0.25)), (1.0, (-0.18, 0.12, -0.62))], u),
        foot_l_pitch=1.1 * sstep(u),
        foot_r_pitch=1.1 * sstep(u),
        hand_l=eval_kf([(0.0, (0.26, 0.90, 0.05)), (0.4, (0.42, 0.92, 0.50)), (1.0, (0.34, 0.16, 0.78))], u),
        hand_r=eval_kf([(0.0, (-0.26, 0.90, 0.05)), (0.4, (-0.42, 0.92, 0.45)), (1.0, (-0.30, 0.16, 0.72))], u),
        elbow_pole_l=(0.9, 0.2, 0.0),
        elbow_pole_r=(-0.9, 0.2, 0.0),
    )

def anim_get_up(u):
    return anim_fall_down(1.0 - sstep(u))

ANIMS = [
    ('Idle',       3.20, 24, True,  anim_idle),
    ('IdleLook',   4.00, 24, True,  anim_idle_look),
    ('IdlePhone',  3.60, 24, True,  anim_idle_phone),
    ('Walk',       0.96, 30, True,  anim_walk),
    ('WalkCasual', 1.24, 24, True,  anim_walk_casual),
    ('Startled',   0.70, 30, False, anim_startled),
    ('Cower',      1.80, 24, True,  anim_cower),
    ('BittenJump', 0.96, 30, False, anim_bitten_jump),
    ('PanicRun',   0.48, 30, True,  anim_panic_run),
    ('ClutchRun',  0.54, 30, True,  anim_clutch_run),
    ('ChaseRun',   0.50, 30, True,  anim_chase_run),
    ('PointAlert', 0.85, 24, False, anim_point_alert),
    ('ShooKick',   0.70, 30, False, anim_shoo_kick),
    ('FallDown',   0.85, 24, False, anim_fall_down),
    ('GetUp',      0.90, 24, False, anim_get_up),
]

# Quick FK sanity check on BittenJump peak and Walk stance!
hp, lr = anim_bitten_jump(0.36)
wp, _ = eval_fk(hp, lr)
print(f"IK check BittenJump@0.36: Hips={wp[0].round(2)} Hand_L={wp[BONE_IDX['Hand_L']].round(2)} Hand_R={wp[BONE_IDX['Hand_R']].round(2)} (butt rel={(wp[BONE_IDX['Hand_L']]-wp[0]).round(2)})")
hp, lr = anim_idle(0.0)
wp, _ = eval_fk(hp, lr)
print(f"IK check Idle@0.00: Foot_L={wp[BONE_IDX['Foot_L']].round(2)} Hand_L={wp[BONE_IDX['Hand_L']].round(2)} Knee_L={wp[BONE_IDX['LowerLeg_L']].round(2)}")

# ==============================================================================
# 5. GROUP PEOPLE & ATTACH PROPS (SKIP 6 KIDS)
# ==============================================================================
PROP_OVERRIDES = {
    'swimming-mask':    ('man-diving', 'Head'),
    'diving-equipment': ('man-diving', 'Chest'),
}

SKIP_PREFIXES = ('boy-', 'girl-')
PROP_NAMES = {
    'swimming-mask', 'diving-equipment', 'plety', 'wrench', 'reporter-mic',
    'plunger', 'tennis-racket', 'mirror-mouth', 'flask', 'tennis-racket.001',
    'sword-pirate', 'bone',
}

# Build cell info for each mesh
mesh_info = []
for i, m in enumerate(pg['meshes']):
    nm = names_list[i]['name']
    acc = accs[m['primitives'][0]['attributes']['POSITION']]
    mn, mx = acc['min'], acc['max']
    cx, cz = (mn[0] + mx[0]) / 2.0, (mn[2] + mx[2]) / 2.0
    gx = round((cx - 2.5) / 5.0) * 5.0 + 2.5
    gz = round(cz / 2.0) * 2.0
    mesh_info.append({'idx': i, 'name': nm, 'verts': acc['count'], 'gx': gx, 'gz': gz, 'min': mn, 'max': mx})

# Map cell -> main adult mesh
adults_by_name = {}
adults_by_cell = {}
for mi in mesh_info:
    nm = mi['name']
    if nm in PROP_NAMES or nm.startswith(SKIP_PREFIXES):
        continue
    mi['props'] = []
    adults_by_name[nm] = mi
    adults_by_cell[(mi['gx'], mi['gz'])] = mi

# Attach every prop
for mi in mesh_info:
    nm = mi['name']
    if nm not in PROP_NAMES:
        continue
    if nm in PROP_OVERRIDES:
        target_name, bone_name = PROP_OVERRIDES[nm]
        adults_by_name[target_name]['props'].append((mi, bone_name))
    else:
        owner = adults_by_cell.get((mi['gx'], mi['gz']))
        if owner is None:
            print(f"WARNING: orphan prop {nm}")
            continue
        # Hand props sit near x ~ -0.85 -> Hand_R
        rel_x = (mi['min'][0] + mi['max'][0]) / 2.0 - mi['gx']
        bone_name = 'Hand_R' if rel_x < 0 else 'Hand_L'
        owner['props'].append((mi, bone_name))

adults = sorted(adults_by_name.values(), key=lambda x: x['name'])
print(f"Prepared {len(adults)} rigged adult characters (skipped 6 kids), attached {sum(len(a['props']) for a in adults)} props.")

# ==============================================================================
# 6. ROLE & RUSSIAN DISPLAY LABEL CLASSIFICATION
# ==============================================================================
POLICE_SET = {'man-police', 'woman-police', 'man-officer-swat', 'man-soldier', 'woman-soldier', 'man-naval-officer', 'woman-naval-officer'}
TOUGH_SET = {'man-boxer', 'woman-boxer', 'man-weightlifter', 'woman-weightlifter', 'man-sumo', 'woman-sumo', 'man-lumberjack', 'woman-lumberjack', 'man-fire', 'woman-fire', 'man-construction-worker', 'woman-construction-worker', 'man-actionhero', 'woman-actionhero'}
VIP_SET = {
    'man-claus', 'woman-claus', 'man-superhero', 'woman-superhero', 'man-astronaut', 'woman-astronaut',
    'man-knight', 'man-wizard', 'man-viking', 'woman-viking', 'man-pirate', 'woman-pirate',
    'man-ninja', 'woman-ninja', 'man-clown', 'woman-clown', 'man-yeti', 'woman-yeti',
    'man-mummy', 'woman-mummy', 'man-skeleton', 'man-zombie', 'woman-zombie',
    'man-prehistoric', 'woman-prehistoric', 'man-cowboy', 'woman-cowgirl', 'man-judge', 'woman-judge',
}

RU_LABELS = {
    'actionhero': 'Герой боевика', 'astronaut': 'Космонавт', 'basketball-player': 'Баскетболист',
    'boxer': 'Боксёр', 'business': 'Офисник', 'butler': 'Дворецкий', 'carpenter': 'Плотник',
    'casual': 'Прохожий', 'casual-shorts': 'Турист в шортах', 'chef': 'Шеф-повар',
    'claus': 'Дед Мороз', 'clown': 'Клоун', 'coat-winter': 'Горожанин',
    'construction-worker': 'Строитель', 'cowboy': 'Ковбой', 'cowgirl': 'Ковбойша',
    'cyclist': 'Велосипедист', 'dentist': 'Стоматолог', 'diving': 'Дайвер',
    'doctor': 'Врач', 'eskimo': 'Полярник', 'explorer': 'Исследователь',
    'farm': 'Фермер', 'fire': 'Пожарный', 'hazard': 'Химзащита', 'homeless': 'Бродяга',
    'judge': 'Судья', 'knight': 'Рыцарь', 'large': 'Толстяк', 'lumberjack': 'Лесоруб',
    'maid': 'Горничная', 'mechanic': 'Механик', 'metalhead': 'Металлист',
    'mummy': 'Мумия', 'naval-officer': 'Моряк', 'ninja': 'Ниндзя',
    'officer-swat': 'Спецназовец', 'paramedic': 'Фельдшер', 'pilot': 'Пилот',
    'pirate': 'Пират', 'plumber': 'Сантехник', 'police': 'Полицейский',
    'post': 'Почтальон', 'prehistoric': 'Пещерный', 'punk': 'Панк',
    'race-car-driver': 'Гонщица', 'race-driver': 'Гонщик', 'reporter': 'Репортёр',
    'scientist': 'Учёный', 'skate': 'Скейтер', 'skeleton': 'Скелет', 'ski': 'Лыжник',
    'soldier': 'Военный', 'sumo': 'Сумоист', 'superhero': 'Супергерой',
    'swimsuit': 'Пляжник', 'tennis': 'Теннисист', 'viking': 'Викинг',
    'weightlifter': 'Качок', 'wizard': 'Волшебник', 'yeti': 'Йети', 'zombie': 'Зомби',
}

def classify(nm):
    base = nm.replace('woman-', '', 1).replace('man-', '', 1)
    label = RU_LABELS.get(base, nm)
    if nm == 'woman-claus': label = 'Снегурочка'
    elif nm == 'woman-business': label = 'Бизнесвумен'
    elif nm == 'woman-police': label = 'Коп-девушка'
    elif nm == 'woman-casual': label = 'Прохожая'
    elif nm == 'woman-large': label = 'Пышка'
    if nm in POLICE_SET:
        pts = 350 if 'swat' in nm else 250
        return {'role': 'police', 'label': label, 'points': pts, 'speed': 1.08 if 'swat' in nm else 1.0}
    if nm in VIP_SET:
        pts = 500 if any(k in nm for k in ('claus', 'superhero', 'astronaut', 'wizard', 'yeti')) else 300
        return {'role': 'vip', 'label': label, 'points': pts, 'speed': 1.05}
    if nm in TOUGH_SET:
        return {'role': 'tough', 'label': label, 'points': 180, 'speed': 0.96}
    # Slightly higher spawn weight for everyday city folks
    city_core = any(k in nm for k in ('business', 'casual', 'coat-winter', 'post', 'chef', 'doctor', 'reporter', 'skate', 'cyclist', 'plumber', 'mechanic', 'dentist', 'paramedic', 'butler', 'maid', 'punk', 'metalhead', 'large', 'homeless', 'scientist', 'basketball', 'tennis'))
    return {'role': 'civilian', 'label': label, 'points': 100, 'speed': 1.0, 'common': city_core}

# ==============================================================================
# 7. WRITE COMBINED RIGGED & ANIMATED GLB (1 shared skeleton, 112 SkinnedMeshes, 15 clips!)
# ==============================================================================
bin_parts = []
bin_len = 0
buffer_views = []
accessors = []

def pad4():
    global bin_len
    r = bin_len % 4
    if r:
        bin_parts.append(b'\x00' * (4 - r))
        bin_len += 4 - r

def add_bv(data: bytes, target=None):
    global bin_len
    pad4()
    off = bin_len
    bin_parts.append(data)
    bin_len += len(data)
    bv = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
    if target is not None:
        bv['target'] = target
    buffer_views.append(bv)
    return len(buffer_views) - 1

def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target=None, normalized=False, minmax=False):
    raw = np.ascontiguousarray(arr).tobytes()
    bvi = add_bv(raw, target)
    acc = {
        'bufferView': bvi,
        'byteOffset': 0,
        'componentType': comp_type,
        'count': len(arr),
        'type': acc_type,
    }
    if normalized:
        acc['normalized'] = True
    if minmax:
        acc['min'] = [float(x) for x in arr.min(axis=0)] if arr.ndim > 1 else [float(arr.min())]
        acc['max'] = [float(x) for x in arr.max(axis=0)] if arr.ndim > 1 else [float(arr.max())]
    accessors.append(acc)
    return len(accessors) - 1

# Embed exact user color-atlas.png
with open(os.path.join(SRC_DIR, 'textures', 'color-atlas.png'), 'rb') as f:
    atlas_bytes = f.read()
atlas_bv = add_bv(atlas_bytes, None)

# Nodes:
# 0: RigRoot
# 1..21: 21 skeleton joints (1 + bone_idx)
# 22..22+111: 112 SkinnedMesh nodes
nodes = [{'name': 'RigRoot', 'children': [1]}]
bone_children = defaultdict(list)
for i, (nm, par, _) in enumerate(BONES):
    if par >= 0:
        bone_children[par].append(1 + i)

for i, (nm, par, _) in enumerate(BONES):
    nd = {
        'name': nm,
        'translation': [float(x) for x in BONE_OFF[i]],
        'rotation': [0.0, 0.0, 0.0, 1.0],
        'scale': [1.0, 1.0, 1.0],
    }
    if bone_children[i]:
        nd['children'] = bone_children[i]
    nodes.append(nd)

# Inverse bind matrices (identity rot -> pure translation by -BONE_POS[i], column-major!)
ibms = np.zeros((NUM_BONES, 4, 4), dtype='<f4')
for i in range(NUM_BONES):
    m = np.eye(4, dtype='<f4')
    # glTF stores matrices column-major, so row 3 (when transposed) holds translation
    m[3, 0] = -BONE_POS[i, 0]
    m[3, 1] = -BONE_POS[i, 1]
    m[3, 2] = -BONE_POS[i, 2]
    ibms[i] = m
ibm_acc = add_acc(ibms.reshape(NUM_BONES, 16), 5126, 'MAT4')

skins = [{
    'name': 'HumanoidRig',
    'inverseBindMatrices': ibm_acc,
    'skeleton': 1,
    'joints': [1 + i for i in range(NUM_BONES)],
}]

meshes = []
manifest = []
scene_nodes = [0]

total_verts = 0
for ad in adults:
    prim = pg['meshes'][ad['idx']]['primitives'][0]
    pos = read_acc(prim['attributes']['POSITION']).astype('<f4')
    nrm = read_acc(prim['attributes']['NORMAL']).astype('<f4')
    uv0 = read_acc(prim['attributes']['TEXCOORD_0']).astype('<f4')
    idx = read_acc(prim['indices']).reshape(-1).astype('<u4')

    # Center to canonical (gx, 0, gz), seat soles at y=0
    min_y = float(np.percentile(pos[:, 1], 0.5))
    if abs(min_y) > 0.03:
        min_y = float(pos[:, 1].min())
    pos[:, 0] -= ad['gx']
    pos[:, 1] -= min_y
    pos[:, 2] -= ad['gz']

    joints, weights = compute_weights(pos)

    # Append rigid props
    all_pos, all_nrm, all_uv, all_j, all_w, all_idx = [pos], [nrm], [uv0], [joints], [weights], [idx]
    v_off = len(pos)
    prop_names = []
    for prop_mi, bone_name in ad['props']:
        pp = pg['meshes'][prop_mi['idx']]['primitives'][0]
        ppos = read_acc(pp['attributes']['POSITION']).astype('<f4')
        pnrm = read_acc(pp['attributes']['NORMAL']).astype('<f4')
        puv  = read_acc(pp['attributes']['TEXCOORD_0']).astype('<f4')
        pidx = read_acc(pp['indices']).reshape(-1).astype('<u4') + v_off
        ppos[:, 0] -= prop_mi['gx']
        ppos[:, 1] -= min_y
        ppos[:, 2] -= prop_mi['gz']
        pj = np.zeros((len(ppos), 4), dtype=np.uint8)
        pj[:, 0] = BONE_IDX[bone_name]
        pw = np.zeros((len(ppos), 4), dtype=np.uint8)
        pw[:, 0] = 255
        all_pos.append(ppos); all_nrm.append(pnrm); all_uv.append(puv)
        all_j.append(pj); all_w.append(pw); all_idx.append(pidx)
        v_off += len(ppos)
        prop_names.append(prop_mi['name'])

    c_pos = np.concatenate(all_pos, axis=0).astype('<f4')
    c_nrm = np.concatenate(all_nrm, axis=0).astype('<f4')
    # Renormalize normals cleanly
    nl = np.linalg.norm(c_nrm, axis=1, keepdims=True)
    c_nrm = np.where(nl > 1e-6, c_nrm / nl, np.array([[0, 1, 0]], dtype='<f4')).astype('<f4')
    c_uv  = np.concatenate(all_uv, axis=0).astype('<f4')
    c_j   = np.concatenate(all_j, axis=0).astype(np.uint8)
    c_w   = np.concatenate(all_w, axis=0).astype(np.uint8)
    c_idx = np.concatenate(all_idx, axis=0)
    idx_type = 5123 if c_idx.max() <= 65535 else 5125
    c_idx = c_idx.astype('<u2' if idx_type == 5123 else '<u4')

    total_verts += len(c_pos)
    a_pos = add_acc(c_pos, 5126, 'VEC3', 34962, minmax=True)
    a_nrm = add_acc(c_nrm, 5126, 'VEC3', 34962)
    a_uv  = add_acc(c_uv,  5126, 'VEC2', 34962)
    a_j   = add_acc(c_j,   5121, 'VEC4', 34962)
    a_w   = add_acc(c_w,   5121, 'VEC4', 34962, normalized=True)
    a_idx = add_acc(c_idx, idx_type, 'SCALAR', 34963)

    mesh_i = len(meshes)
    meshes.append({
        'name': ad['name'],
        'primitives': [{
            'attributes': {
                'POSITION': a_pos,
                'NORMAL': a_nrm,
                'TEXCOORD_0': a_uv,
                'JOINTS_0': a_j,
                'WEIGHTS_0': a_w,
            },
            'indices': a_idx,
            'material': 0,
            'mode': 4,
        }]
    })
    node_i = len(nodes)
    nodes.append({'name': ad['name'], 'mesh': mesh_i, 'skin': 0})
    scene_nodes.append(node_i)

    meta = classify(ad['name'])
    meta['id'] = ad['name']
    meta['props'] = prop_names
    meta['height'] = round(float(c_pos[:, 1].max()), 2)
    manifest.append(meta)

# Bake all 15 animations (with quaternion sign continuity for smooth slerp!)
gltf_anims = []
for name, dur, fps, loop, fn in ANIMS:
    n_steps = max(2, int(round(dur * fps)))
    n_frames = n_steps + 1
    times = np.linspace(0.0, dur, n_frames, dtype='<f4')
    t_acc = add_acc(times, 5126, 'SCALAR', minmax=True)

    hips_tr = np.zeros((n_frames, 3), dtype='<f4')
    bone_qs = np.zeros((NUM_BONES, n_frames, 4), dtype='<f4')
    for f_i in range(n_frames):
        u = (f_i / n_steps)
        if loop and f_i == n_steps:
            u = 0.0
        hp, lr = fn(u)
        hips_tr[f_i] = hp.astype('<f4')
        for b_i in range(NUM_BONES):
            q = lr[b_i].astype(np.float64)
            if f_i > 0 and np.dot(q, bone_qs[b_i, f_i - 1]) < 0.0:
                q = -q
            bone_qs[b_i, f_i] = q.astype('<f4')

    samplers = []
    channels = []
    # Hips translation
    ht_acc = add_acc(hips_tr, 5126, 'VEC3')
    samplers.append({'input': t_acc, 'interpolation': 'LINEAR', 'output': ht_acc})
    channels.append({'sampler': len(samplers) - 1, 'target': {'node': 1, 'path': 'translation'}})
    # All bone rotations
    for b_i in range(NUM_BONES):
        rq = bone_qs[b_i]
        # Keep only if animated (skip pure constant identity bones to save bytes? Keep all for clean crossfades!)
        rq_acc = add_acc(rq, 5126, 'VEC4')
        samplers.append({'input': t_acc, 'interpolation': 'LINEAR', 'output': rq_acc})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': 1 + b_i, 'path': 'rotation'}})

    gltf_anims.append({'name': name, 'samplers': samplers, 'channels': channels})

pad4()
full_bin = b''.join(bin_parts)

gltf = {
    'asset': {'version': '2.0', 'generator': 'gaf-build-people'},
    'scene': 0,
    'scenes': [{'name': 'PeoplePack', 'nodes': scene_nodes}],
    'nodes': nodes,
    'meshes': meshes,
    'skins': skins,
    'materials': [{
        'name': 'LOWPOLY-COLORS',
        'doubleSided': True,
        'alphaMode': 'OPAQUE',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1, 1, 1, 1],
            'baseColorTexture': {'index': 0, 'texCoord': 0},
            'metallicFactor': 0.03,
            'roughnessFactor': 0.78,
        }
    }],
    'textures': [{'sampler': 0, 'source': 0, 'name': 'color-atlas'}],
    'images': [{'name': 'color-atlas', 'bufferView': atlas_bv, 'mimeType': 'image/png'}],
    'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
    'animations': gltf_anims,
    'accessors': accessors,
    'bufferViews': buffer_views,
    'buffers': [{'byteLength': len(full_bin)}],
}

json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
while len(json_bytes) % 4:
    json_bytes += b' '

total_len = 12 + 8 + len(json_bytes) + 8 + len(full_bin)
with open(OUT_GLB, 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, total_len))
    f.write(struct.pack('<II', len(json_bytes), 0x4E4F534A))
    f.write(json_bytes)
    f.write(struct.pack('<II', len(full_bin), 0x004E4942))
    f.write(full_bin)

with open(OUT_MANIFEST, 'w', encoding='utf-8') as f:
    json.dump({
        'characters': manifest,
        'animations': [{'name': a[0], 'duration': a[1], 'loop': a[3]} for a in ANIMS],
    }, f, ensure_ascii=False, indent=2)

print(f"Wrote {OUT_GLB}: {total_len/1e6:.2f} MB ({len(adults)} rigged adults, {total_verts} verts, {len(gltf_anims)} animations)")
by_role = defaultdict(int)
for m in manifest: by_role[m['role']] += 1
print("Roles:", dict(by_role))
