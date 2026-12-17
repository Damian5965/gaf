#!/usr/bin/env python3
"""
Extract clean, individual, axis-aligned 3D prefabs (vehicles with spinning wheels,
buildings, houses, skyscrapers, trees, bushes, fountain, playground, street props)
from /tmp/city_source.glb (POLYGON Mini - City Pack, already scaled x3.5 with fixed
Metallic_ORM roughness) into:
  - public/models/city_kit.glb   (single lightweight GLB with all 5 materials & textures)
  - public/models/city_kit.json  (exact prefab dimensions & category tags)
"""

import io
import json
import math
import os
import struct
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

SRC_GLB = '/tmp/city_source.glb'
OUT_GLB = '/home/user/gaf/public/models/city_kit.glb'
OUT_JSON = '/home/user/gaf/public/models/city_kit.json'


def pad4(buf: bytearray) -> None:
    rem = len(buf) & 3
    if rem:
        buf.extend(b'\x00' * (4 - rem))


def load_source():
    with open(SRC_GLB, 'rb') as f:
        data = f.read()
    jlen, _ = struct.unpack_from('<II', data, 12)
    g = json.loads(data[20:20 + jlen])
    blen, _ = struct.unpack_from('<II', data, 20 + jlen)
    b = data[28 + jlen:28 + jlen + blen]

    def acc(i):
        a = g['accessors'][i]
        bv = g['bufferViews'][a['bufferView']]
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        dt = np.dtype({5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']])
        return np.frombuffer(b, dt, a['count'] * nc, off).reshape(a['count'], nc)

    # Preserve all 5 embedded images verbatim
    raw_imgs = []
    pil_imgs = []
    for im in g['images']:
        bv = g['bufferViews'][im['bufferView']]
        raw = b[bv['byteOffset']:bv['byteOffset'] + bv['byteLength']]
        raw_imgs.append((im['name'], im['mimeType'], raw))
        pil_imgs.append(np.array(Image.open(io.BytesIO(raw)).convert('RGB')))

    tex_map = {0: pil_imgs[0], 1: pil_imgs[2], 2: pil_imgs[3], 3: pil_imgs[4], 4: pil_imgs[0]}

    Ps, Ns, UVs, Ts, Ms, Cs = [], [], [], [], [], []
    vo = 0
    for m in g['meshes']:
        p = m['primitives'][0]
        pos = acc(p['attributes']['POSITION']).astype(np.float32)
        nrm = acc(p['attributes']['NORMAL']).astype(np.float32)
        uv = acc(p['attributes']['TEXCOORD_0']).astype(np.float32)
        idx = acc(p['indices']).reshape(-1, 3).astype(np.int32)
        mi = int(p['material'])
        tex = tex_map[mi]
        th, tw = tex.shape[:2]
        tuv = (uv[idx[:, 0]] + uv[idx[:, 1]] + uv[idx[:, 2]]) / 3.0
        col = tex[
            np.clip(((tuv[:, 1] % 1.0) * (th - 1)).astype(np.int32), 0, th - 1),
            np.clip(((tuv[:, 0] % 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1),
        ]
        Ps.append(pos)
        Ns.append(nrm)
        UVs.append(uv)
        Ts.append(idx + vo)
        Ms.append(np.full(len(idx), mi, dtype=np.int8))
        Cs.append(col)
        vo += len(pos)

    return (
        g, raw_imgs, tex_map,
        np.concatenate(Ps), np.concatenate(Ns), np.concatenate(UVs),
        np.concatenate(Ts), np.concatenate(Ms), np.concatenate(Cs),
    )


def build_components(P, T, M, C):
    p0, p1, p2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    ar = 0.5 * np.linalg.norm(fn, axis=1)
    ny = np.abs(fn[:, 1]) / np.maximum(2 * ar, 1e-8)
    ymin = np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])
    ymax = np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])

    r, gr, bl = C[:, 0].astype(int), C[:, 1].astype(int), C[:, 2].astype(int)
    is_asph = (np.abs(r - 67) + np.abs(gr - 72) + np.abs(bl - 81) < 30) | (np.abs(r - 88) + np.abs(gr - 96) + np.abs(bl - 101) < 22)
    is_side = (np.abs(r - 179) + np.abs(gr - 173) + np.abs(bl - 164) < 32) | (np.abs(r - 164) + np.abs(gr - 158) + np.abs(bl - 150) < 26)
    is_grass = (gr > r + 2) & (gr > bl + 22) & (gr >= 95) & (gr <= 185)
    is_dirt = (np.abs(r - 139) + np.abs(gr - 100) + np.abs(bl - 57) < 42) | (np.abs(r - 120) + np.abs(gr - 86) + np.abs(bl - 48) < 35)

    # Strip hex ground slabs, cliff skirts, water sea hexes, road asphalt sheets, and big vertical hex walls
    is_terrain = (
        (M == 4)
        | (ymin < -6.5)
        | ((ny > 0.96) & (ar > 3.2) & (is_asph | is_side | is_grass | is_dirt) & (ymax < 7.0))
        | ((ny < 0.15) & (is_dirt | is_side | is_asph | is_grass) & ((ymax - ymin) > 0.7) & (ar > 1.8) & (ymin < 6.0))
        | ((ny > 0.98) & (ar > 0.8) & is_asph & (ymax < 5.0))
    )
    keep = np.where(~is_terrain)[0]
    tk = T[keep]

    # Weld vertices within 2cm to join split UV/normal seams per discrete mesh object
    qP = np.round(P * 50.0).astype(np.int32)
    _, inv = np.unique(qP, axis=0, return_inverse=True)
    nv = int(inv.max()) + 1
    par = list(range(nv))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    i0, i1, i2 = inv[tk[:, 0]], inv[tk[:, 1]], inv[tk[:, 2]]
    for a, bb, c in zip(i0, i1, i2):
        ra, rb, rc = find(int(a)), find(int(bb)), find(int(c))
        if ra != rb:
            par[ra] = rb
            ra = rb
        if ra != rc:
            par[ra] = rc

    groups = defaultdict(list)
    for ki, ti in enumerate(keep):
        groups[find(int(i0[ki]))].append(int(ti))

    comps = []
    for tl in groups.values():
        arr = np.array(tl, dtype=np.int32)
        pts = P[T[arr]].reshape(-1, 3)
        mn = pts.min(0)
        mx = pts.max(0)
        sz = mx - mn
        # Drop huge straggling hex border lines / curb strips
        if max(sz[0], sz[2]) > 26.0:
            continue
        comps.append({
            'tris': arr,
            'min': mn,
            'max': mx,
            'sz': sz,
            'ctr': (mn + mx) * 0.5,
            'ntris': len(arr),
            'rgb': C[arr].mean(0),
            'mats': set(int(x) for x in M[arr]),
        })
    print(f"Built {len(comps)} clean non-terrain components")
    return comps


def rot_y(pts, deg):
    if abs(deg) < 1e-4:
        return pts.copy()
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    out = pts.copy()
    out[:, 0] = pts[:, 0] * c + pts[:, 2] * s
    out[:, 2] = -pts[:, 0] * s + pts[:, 2] * c
    return out


# Specs: name, (x0, x1, z0, z1), y_min, y_max, yaw_deg, req_mat (None or int)
# All vehicles are aligned so their FRONT faces strictly +Z!
VEHICLE_SPECS = [
    ('veh_police',      (-27.2, -20.8, -32.6, -28.6), -4.0,  2.5,   90.0, None),
    ('veh_taxi',        ( -8.5,  -4.6,  27.8,  34.2), -1.0,  6.0,    0.0, None),
    ('veh_yellow_suv',  (-20.4, -13.8, -12.2,  -8.6), -2.5,  3.0,  -90.0, 1),
    ('veh_blue_sport',  (-29.4, -22.8,  -7.8,  -4.2), -2.5,  2.5,   90.0, 3),
    ('veh_red_van',     (-28.0, -21.6, -12.4,  -8.2), -2.5,  3.0,   83.4, 2),
    ('veh_pickup',      ( -2.2,   4.4,  21.5,  25.6), -1.0,  5.5,   90.0, None),
    ('veh_muscle',      ( -2.6,   4.2,  18.0,  21.6), -1.0,  5.5,   90.0, None),
    ('veh_blue_suv',    ( -2.4,   3.6,  25.8,  29.5), -1.0,  5.5,   90.0, None),
    ('veh_school_bus',  ( -7.4,  -3.4,   4.2,  11.6), -2.0,  5.5,  180.0, None),
    ('veh_city_bus',    ( -3.0,   5.9,  39.0,  42.6),  1.0,  4.5,   90.0, None),
    ('veh_garbage',     (-12.6,  -5.4, -32.8, -28.2), -3.5,  3.5,   90.0, None),
    ('veh_white_van',   (  0.6,   6.8, -43.0, -39.0), -4.5,  2.0,   90.0, None),
    ('veh_box_truck',   (-28.8, -22.8,  -3.6,  -0.2), -2.5,  3.5,   90.0, None),
    ('veh_ambulance',   ( 13.2,  17.3,  -6.0,   0.0), -0.5,  4.2,  187.8, None),
]

BUILDING_SPECS = [
    # (name, (x0,x1,z0,z1), ymin, ymax, yaw_deg)
    ('bld_diner',          (-20.8,  -8.0,  -5.5,   6.2), -1.5, 14.0,   0.0),
    ('bld_downtown_strip', ( -1.5,   9.0,  -5.5,  14.2), -1.0, 22.0,   0.0),
    ('bld_downtown_south', (-12.5,   7.2,  41.8,  51.5),  0.5, 22.0,   0.0),
    ('bld_house_brown',    (-26.8, -14.2, -25.2, -13.2), -3.0, 12.0,   0.0),
    ('bld_house_grey',     (-32.2, -14.5,   6.8,  16.5),  0.5, 14.0,   0.0),
    ('bld_house_blue',     (-27.8, -13.0,  25.2,  37.6),  2.0, 18.0,   0.0),
    ('bld_cottage_grey',   (-42.2, -29.8,  21.5,  28.0),  1.0, 14.0,   0.0),
    ('bld_cottage_dark',   (-42.2, -34.5,  31.2,  38.2),  3.0, 16.0,   0.0),
    ('bld_shop_brick',     ( 21.0,  29.8, -54.0, -45.8), -5.0, 16.0,   0.0),
    ('bld_shop_tan',       ( 20.2,  30.2, -39.5, -30.5), -1.5, 18.0,   0.0),
    ('bld_shop_teal',      ( 19.6,  28.8, -30.5, -22.8), -1.5, 16.0,   0.0),
    ('bld_corner_plaza',   ( 17.5,  28.5,  -2.5,   8.5), -1.5, 22.0,  30.0),
    ('bld_church',         (-38.6, -28.2, -20.0, -10.2), -0.5, 18.0, -30.0),
    ('bld_sky_oct',        ( 33.2,  45.8, -44.2, -31.8), -3.0, 28.0,   0.0),
    ('bld_sky_blue',       ( 39.0,  48.5,  10.2,  19.8),  3.0, 30.0,   0.0),
    ('bld_sky_helipad',    ( 22.0,  33.0, -25.0, -14.2), -2.5, 30.0,   0.0),
    ('bld_sky_tan',        (  1.0,   9.8,  52.8,  61.8),  8.0, 30.0,   0.0),
    ('bld_sky_glass',      ( 34.5,  44.0, -30.5, -20.0),  3.0, 30.0,   0.0),
    ('bld_apt_corner',     (-58.5, -37.5,  39.0,  53.5),  6.0, 28.0,   0.0),
]

PROP_SPECS = [
    ('prop_fountain',   (-39.2, -33.2, -28.0, -22.5), -5.0,  4.0,  0.0),
    ('prop_pond',       (-36.4, -31.0,  -3.0,   2.5),  1.0,  6.0,  0.0),
    ('prop_carousel',   (-41.2, -36.0,   3.0,   8.2),  0.5,  7.0,  0.0),
    ('prop_playhouse',  (-39.0, -35.2,   9.2,  12.6),  1.0,  7.0,  0.0),
    ('prop_swings',     ( 20.5,  27.5,  17.5,  26.5),  0.5,  8.0, 30.0),
    ('prop_stall',      (  5.7,   8.8, -28.4, -26.0),  1.6,  6.2,  0.0),
    ('prop_pine_lg',    (-57.9, -54.9,  30.6,  33.7),  4.0, 11.0,  0.0),
    ('prop_pine_md',    (-50.4, -48.3,  25.2,  27.5),  4.0, 10.0,  0.0),
    ('prop_bush',       (-40.9, -38.7, -23.3, -21.2), -4.5, -1.5,  0.0),
    ('prop_bush_sm',    (-41.0, -39.6,  31.6,  33.0),  4.5,  6.5,  0.0),
    ('prop_lamp',       ( -5.5,  -2.4,   2.8,   4.1), -0.5,  7.0,  0.0),
    ('prop_hydrant',    (-25.0, -23.8, -27.9, -26.95),-3.0, -1.0,  0.0),
    ('prop_cone',       (  5.0,   6.2,  36.4,  37.6), -0.5,  2.5,  0.0),
    ('prop_fence',      ( 16.5,  24.2,  25.5,  31.0),  0.5,  6.0, 30.0),
]


def select_vehicle(comps, name, box, ymin, ymax, req_mat=None):
    x0, x1, z0, z1 = box
    picked = []
    for c in comps:
        if x0 <= c['ctr'][0] <= x1 and z0 <= c['ctr'][2] <= z1 and ymin <= c['ctr'][1] <= ymax:
            if req_mat is not None and req_mat not in c['mats']:
                continue
            if max(c['sz'][0], c['sz'][2]) <= 9.5 and c['sz'][1] <= 4.5:
                picked.append(c)
    if not picked:
        return [], []
    # Find body & wheels (wheels are small 40..64 tris, ~0.7..1.1m tall cylinders near bottom)
    base_y = min(c['min'][1] for c in picked)
    wheels = []
    body = []
    for c in picked:
        is_wheel = (
            24 <= c['ntris'] <= 72
            and 0.55 <= c['sz'][1] <= 1.25
            and min(c['sz'][0], c['sz'][2]) <= 0.65
            and max(c['sz'][0], c['sz'][2]) <= 1.25
            and c['min'][1] <= base_y + 0.35
        )
        if is_wheel:
            wheels.append(c)
        else:
            body.append(c)
    return body, wheels


def select_box(comps, box, ymin, ymax, is_prop=False, name=''):
    x0, x1, z0, z1 = box
    picked = []
    for c in comps:
        if x0 <= c['ctr'][0] <= x1 and z0 <= c['ctr'][2] <= z1 and ymin <= c['ctr'][1] <= ymax:
            if is_prop and max(c['sz'][0], c['sz'][2]) > 9.5:
                continue
            # Drop thin stray wire/curb strips or detached white picket fence boards on specific prefabs
                continue
            if name == 'prop_playhouse' and c['rgb'][0] > 175 and c['rgb'][1] > 175 and c['rgb'][2] > 175 and c['ntris'] <= 48:
                continue
            if name == 'prop_pond' and c['ntris'] < 60 and c['rgb'][1] > c['rgb'][0] + 15:
                continue
            picked.append(c)
    return picked


def pca_yaw_correction(pts):
    """Estimate tiny residual yaw offset from dominant long horizontal axis (for rotated vans/ambulances)."""
    xy = pts[:, [0, 2]] - pts[:, [0, 2]].mean(0)
    cov = np.cov(xy.T)
    vals, vecs = np.linalg.eigh(cov)
    long_v = vecs[:, 1]
    ang = math.degrees(math.atan2(long_v[0], long_v[1]))
    # Wrap to [-45, 45] or snap to nearest 90
    return ang


def render_preview_tile(P_local, T_list_mat, tex_map, W=240, H=200, label='', show_fwd=False, yaw=0.65, pitch=0.38):
    if len(T_list_mat) == 0:
        img = Image.new('RGB', (W, H), (80, 30, 30))
        ImageDraw.Draw(img).text((8, 8), label + ' EMPTY', fill=(255, 255, 255))
        return img
    mn, mx = P_local.min(0), P_local.max(0)
    ctr = (mn + mx) * 0.5
    rad = max(float(np.linalg.norm(mx - mn)) * 0.55, 0.5)
    dist = rad * 2.45
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cam = ctr + np.array([sy * cp * dist, sp * dist, cy * cp * dist], dtype=np.float32)
    fwd = ctr - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0, 1, 0], dtype=np.float32))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = H * 1.15

    rel = P_local - cam
    vx = rel @ right
    vy = rel @ up
    vz = rel @ fwd
    sx = W * 0.5 + vx / np.maximum(vz, 0.05) * f
    sy_ = H * 0.5 - vy / np.maximum(vz, 0.05) * f

    img = Image.new('RGB', (W, H), (206, 226, 244))
    dr = ImageDraw.Draw(img)

    # Sort all tris
    all_tris = []
    ld = np.array([0.45, 0.8, 0.4], dtype=np.float32)
    ld /= np.linalg.norm(ld)
    for (i0, i1, i2, col) in T_list_mat:
        zc = (vz[i0] + vz[i1] + vz[i2]) / 3.0
        if zc <= 0.05:
            continue
        all_tris.append((zc, i0, i1, i2, col))
    all_tris.sort(key=lambda x: -x[0])
    for _, i0, i1, i2, col in all_tris:
        dr.polygon([(sx[i0], sy_[i0]), (sx[i1], sy_[i1]), (sx[i2], sy_[i2])], fill=col)

    if show_fwd:
        # Draw bright RED arrow from origin pointing toward +Z (front!)
        a = np.array([0, ctr[1], 0], dtype=np.float32) - cam
        bb = np.array([0, ctr[1], rad * 1.25], dtype=np.float32) - cam
        ax, ay = W * 0.5 + (a @ right) / (a @ fwd) * f, H * 0.5 - (a @ up) / (a @ fwd) * f
        bx, by = W * 0.5 + (bb @ right) / (bb @ fwd) * f, H * 0.5 - (bb @ up) / (bb @ fwd) * f
        dr.line([(ax, ay), (bx, by)], fill=(255, 20, 20), width=4)
        dr.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=(255, 20, 20))
        dr.text((bx + 6, by - 6), '+Z', fill=(220, 0, 0))

    sz = mx - mn
    dr.rectangle([0, 0, W, 22], fill=(18, 24, 36))
    dr.text((5, 4), f"{label} ({sz[0]:.1f}x{sz[1]:.1f}x{sz[2]:.1f})", fill=(255, 235, 130))
    return img


def main():
    g, raw_imgs, tex_map, P, N, UV, T, M, C = load_source()
    comps = build_components(P, T, M, C)

    # First check dumpster location near (-2, -18) or scan
    bin_buf = bytearray()
    buffer_views = []
    accessors = []

    def add_bv(data: bytes, target=None):
        pad4(bin_buf)
        off = len(bin_buf)
        bin_buf.extend(data)
        bv = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
        if target is not None:
            bv['target'] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    def add_acc(arr: np.ndarray, ct: int, atype: str, target=None, minmax=False):
        bv = add_bv(np.ascontiguousarray(arr).tobytes(), target)
        a = {'bufferView': bv, 'componentType': ct, 'count': int(arr.shape[0]), 'type': atype}
        if minmax:
            a['min'] = [float(x) for x in arr.min(0)]
            a['max'] = [float(x) for x in arr.max(0)]
        accessors.append(a)
        return len(accessors) - 1

    images, textures = [], []
    for i, (iname, mime, raw) in enumerate(raw_imgs):
        bv = add_bv(raw)
        images.append({'name': iname, 'mimeType': mime, 'bufferView': bv})
        textures.append({'source': i, 'sampler': 0})

    samplers = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}]
    materials = g['materials']

    meshes = []
    nodes = []
    root_children = []
    manifest = {}

    def pack_mesh(name, tris_arr, origin, yaw_deg):
        """Pack a set of global triangle indices into a glTF mesh with per-material primitives."""
        if len(tris_arr) == 0:
            return None, None, None
        sub_t = T[tris_arr]
        sub_m = M[tris_arr]
        uniq_v, inv = np.unique(sub_t.reshape(-1), return_inverse=True)
        local_idx = inv.reshape(-1, 3)
        pos = rot_y(P[uniq_v] - origin, yaw_deg).astype(np.float32)
        nrm = rot_y(N[uniq_v], yaw_deg).astype(np.float32)
        nl = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(nl > 1e-6, nrm / nl, np.array([[0, 1, 0]], dtype=np.float32))
        uv = UV[uniq_v].astype(np.float32)

        a_pos = add_acc(pos, 5126, 'VEC3', 34962, minmax=True)
        a_nrm = add_acc(nrm, 5126, 'VEC3', 34962)
        a_uv = add_acc(uv, 5126, 'VEC2', 34962)

        prims = []
        preview_tris = []
        ld = np.array([0.45, 0.8, 0.4], dtype=np.float32)
        ld /= np.linalg.norm(ld)
        for mi in sorted(set(int(x) for x in sub_m)):
            mask = sub_m == mi
            mi_idx = local_idx[mask].reshape(-1).astype(np.uint16 if len(pos) < 65536 else np.uint32)
            ct = 5123 if len(pos) < 65536 else 5125
            a_idx = add_acc(mi_idx.reshape(-1, 1), ct, 'SCALAR', 34963)
            accessors[a_idx]['count'] = int(len(mi_idx))
            prims.append({
                'attributes': {'POSITION': a_pos, 'NORMAL': a_nrm, 'TEXCOORD_0': a_uv},
                'indices': a_idx,
                'material': mi,
            })
            # Preview tris
            lt = local_idx[mask]
            mc = C[tris_arr[mask]].astype(np.float32)
            p0, p1, p2 = pos[lt[:, 0]], pos[lt[:, 1]], pos[lt[:, 2]]
            fn = np.cross(p1 - p0, p2 - p0)
            fl = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(fl > 1e-6, fn / fl, 0)
            sh = np.clip(0.42 + 0.62 * np.abs(fn @ ld), 0.28, 1.08)
            cc = np.clip(mc * sh[:, None], 0, 255).astype(np.uint8)
            for (i0, i1, i2), rgb in zip(lt, cc):
                preview_tris.append((int(i0), int(i1), int(i2), (int(rgb[0]), int(rgb[1]), int(rgb[2]))))

        mesh_idx = len(meshes)
        meshes.append({'name': name, 'primitives': prims})
        return mesh_idx, pos, preview_tris

    veh_tiles = []
    for name, box, ymin, ymax, yaw_deg, req_mat in VEHICLE_SPECS:
        body_c, wheel_c = select_vehicle(comps, name, box, ymin, ymax, req_mat)
        all_c = body_c + wheel_c
        if not all_c:
            print(f"  WARN empty vehicle: {name}")
            veh_tiles.append(render_preview_tile(np.zeros((0, 3)), [], tex_map, label=name))
            continue
        all_tris = np.concatenate([c['tris'] for c in all_c])
        all_pts = P[T[all_tris]].reshape(-1, 3)
        mn, mx = all_pts.min(0), all_pts.max(0)
        # Pivot at exact bottom-center of the rotated vehicle
        raw_ctr = np.array([(mn[0] + mx[0]) * 0.5, mn[1], (mn[2] + mx[2]) * 0.5], dtype=np.float32)
        rot_pts = rot_y(all_pts - raw_ctr, yaw_deg)
        rmn, rmx = rot_pts.min(0), rot_pts.max(0)
        shift_rot = np.array([(rmn[0] + rmx[0]) * 0.5, rmn[1], (rmn[2] + rmx[2]) * 0.5], dtype=np.float32)
        raw_ctr = raw_ctr + rot_y(shift_rot.reshape(1, 3), -yaw_deg)[0]
        sz = rmx - rmn
        body_tris = np.concatenate([c['tris'] for c in body_c]) if body_c else np.array([], dtype=np.int32)
        children = []
        if len(body_tris):
            bm, _, _ = pack_mesh(name + '_body', body_tris, raw_ctr, yaw_deg)
            nodes.append({'name': name + '_body', 'mesh': bm})
            children.append(len(nodes) - 1)
        for wi, wc in enumerate(wheel_c):
            w_ctr_world = wc['ctr'].copy()
            w_rel = rot_y((w_ctr_world - raw_ctr).reshape(1, 3), yaw_deg)[0]
            wm, _, _ = pack_mesh(f'{name}_wheel_{wi}', wc['tris'], w_ctr_world, yaw_deg)
            nodes.append({
                'name': f'wheel_{wi}',
                'mesh': wm,
                'translation': [float(w_rel[0]), float(w_rel[1]), float(w_rel[2])],
            })
            children.append(len(nodes) - 1)
        nodes.append({'name': name, 'children': children})
        root_children.append(len(nodes) - 1)
        manifest[name] = {'kind': 'vehicle', 'w': round(float(sz[0]), 2), 'h': round(float(sz[1]), 2), 'd': round(float(sz[2]), 2), 'wheels': len(wheel_c), 'tris': int(len(all_tris))}
        print(f"  VEH {name:18s}: tris={len(all_tris):4d} wheels={len(wheel_c)} sz=({sz[0]:.2f}, {sz[1]:.2f}, {sz[2]:.2f})")

        # Render full vehicle preview with +Z red arrow
        _, p_loc, p_tris = pack_mesh_preview_only(P, T, C, all_tris, raw_ctr, yaw_deg)
        veh_tiles.append(render_preview_tile(p_loc, p_tris, tex_map, label=f"{name}[{len(wheel_c)}w]", show_fwd=True, yaw=0.72, pitch=0.32))

    world_tiles = []
    for kind, specs, is_prop in [('building', BUILDING_SPECS, False), ('prop', PROP_SPECS, True)]:
        for name, box, ymin, ymax, yaw_deg in specs:
            picked = select_box(comps, box, ymin, ymax, is_prop=is_prop, name=name)
            if not picked:
                print(f"  WARN empty {kind}: {name}")
                world_tiles.append(render_preview_tile(np.zeros((0, 3)), [], tex_map, label=name))
                continue
            all_tris = np.concatenate([c['tris'] for c in picked])
            all_pts = P[T[all_tris]].reshape(-1, 3)
            mn, mx = all_pts.min(0), all_pts.max(0)
            raw_ctr = np.array([(mn[0] + mx[0]) * 0.5, mn[1], (mn[2] + mx[2]) * 0.5], dtype=np.float32)
            # Re-center using rotated bbox
            rpts = rot_y(all_pts - raw_ctr, yaw_deg)
            rmn, rmx = rpts.min(0), rpts.max(0)
            sz = rmx - rmn
            # Compute origin shift so rotated bbox is centered at (0, sz.y/2, 0)
            shift_rot = np.array([(rmn[0] + rmx[0]) * 0.5, rmn[1], (rmn[2] + rmx[2]) * 0.5], dtype=np.float32)
            origin = raw_ctr + rot_y(shift_rot.reshape(1, 3), -yaw_deg)[0]

            mi_idx, p_loc, p_tris = pack_mesh(name, all_tris, origin, yaw_deg)
            nodes.append({'name': name, 'mesh': mi_idx})
            root_children.append(len(nodes) - 1)
            manifest[name] = {'kind': kind, 'w': round(float(sz[0]), 2), 'h': round(float(sz[1]), 2), 'd': round(float(sz[2]), 2), 'tris': int(len(all_tris))}
            print(f"  {kind[:3].upper()} {name:18s}: tris={len(all_tris):5d} sz=({sz[0]:.2f}, {sz[1]:.2f}, {sz[2]:.2f})")
            world_tiles.append(render_preview_tile(p_loc, p_tris, tex_map, label=name, yaw=0.62, pitch=0.38))

    nodes.append({'name': 'CityKitRoot', 'children': root_children})
    pad4(bin_buf)
    gltf = {
        'asset': {'version': '2.0', 'generator': 'gaf/scripts/build_city_kit.py'},
        'scene': 0,
        'scenes': [{'name': 'CityKit', 'nodes': [len(nodes) - 1]}],
        'nodes': nodes,
        'meshes': meshes,
        'materials': materials,
        'textures': textures,
        'images': images,
        'samplers': samplers,
        'accessors': accessors,
        'bufferViews': buffer_views,
        'buffers': [{'byteLength': len(bin_buf)}],
    }
    jb = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    while len(jb) & 3:
        jb += b' '
    total = 12 + 8 + len(jb) + 8 + len(bin_buf)
    with open(OUT_GLB, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(jb), 0x4E4F534A))
        f.write(jb)
        f.write(struct.pack('<II', len(bin_buf), 0x004E4942))
        f.write(bin_buf)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {OUT_GLB}: {os.path.getsize(OUT_GLB)/1e6:.2f} MB ({len(manifest)} prefabs)")

    # Save contact sheets
    def make_sheet(tiles, cols, path):
        rows = math.ceil(len(tiles) / cols)
        tw, th = 240, 200
        sh = Image.new('RGB', (cols * tw, rows * th), (30, 36, 48))
        for i, t in enumerate(tiles):
            sh.paste(t, ((i % cols) * tw, (i // cols) * th))
        sh.save(path)
        print(f"Saved {path}")

    make_sheet(veh_tiles, 4, '/tmp/kit_vehicles.png')
    make_sheet(world_tiles, 6, '/tmp/kit_world.png')


def pack_mesh_preview_only(P, T, C, tris_arr, origin, yaw_deg):
    sub_t = T[tris_arr]
    uniq_v, inv = np.unique(sub_t.reshape(-1), return_inverse=True)
    lt = inv.reshape(-1, 3)
    pos = rot_y(P[uniq_v] - origin, yaw_deg).astype(np.float32)
    mc = C[tris_arr].astype(np.float32)
    p0, p1, p2 = pos[lt[:, 0]], pos[lt[:, 1]], pos[lt[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(fl > 1e-6, fn / fl, 0)
    ld = np.array([0.45, 0.8, 0.4], dtype=np.float32)
    ld /= np.linalg.norm(ld)
    sh = np.clip(0.42 + 0.62 * np.abs(fn @ ld), 0.28, 1.08)
    cc = np.clip(mc * sh[:, None], 0, 255).astype(np.uint8)
    ptris = [(int(i0), int(i1), int(i2), (int(r), int(g), int(b))) for (i0, i1, i2), (r, g, b) in zip(lt, cc)]
    return None, pos, ptris


if __name__ == '__main__':
    main()
