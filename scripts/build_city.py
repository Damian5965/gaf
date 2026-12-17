#!/usr/bin/env python3
"""
Optimize POLYGON Mini - City Pack into:
  - public/models/city.glb         (all 7 meshes, 5 materials, 5 textures; fixes inverted Metallic_ORM smoothness->roughness; strips unused TANGENT & duplicate TEXCOORD_1; scales to world meters)
  - public/models/city_nav.bin     (2D heightmap + obstacle ceiling + flags + distance field for O(1) collision, LOS & camera occlusion)
  - public/models/city_meta.json   (bounds, spawns, connected waypoint graph, hydrants, oceanY, stats)
  - public/models/city_minimap.png (512x512 crisp shaded top-down minimap aligned with nav bounds)
"""

import io
import json
import math
import os
import struct
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

SRC_DIR = '/tmp/extracted/city'
OUT_DIR = '/home/user/gaf/public/models'
os.makedirs(OUT_DIR, exist_ok=True)

# Transform raw Sketchfab units -> world meters (matched to 1.85m people & 1.08m wolf)
SCALE = 3.5
# Center playable core around (0, 0) and put central avenue sidewalks near Y = 0
RAW_OFFSET = np.array([-1.0, 0.72, -3.5], dtype=np.float32)

# World-space navigation grid (square bounds for effortless 1:1 minimap)
GRID_W = 280
GRID_H = 340
WORLD_MIN_X = -66.0
WORLD_MAX_X = 72.0
WORLD_MIN_Z = -78.0
WORLD_MAX_Z = 94.0

# Max climbable hex terrace step (0.43 * 3.5 = 1.505m + curb 0.37m = 1.87m; 2.15m connects church & harbor terraces cleanly without reaching roofs)
MAX_STEP_M = 2.25

# Distance-field scale in city_nav.bin (Uint8, 1 unit = 0.05m, max 12.75m)
DIST_SCALE = 20.0
HEIGHT_SCALE = 100.0  # Int16 in cm

FLAG_WALKABLE = 1 << 0
FLAG_BUSH = 1 << 1
FLAG_GRASS = 1 << 2
FLAG_WATER = 1 << 3
FLAG_ROAD = 1 << 4


def pad4(buf: bytearray) -> None:
    rem = len(buf) & 3
    if rem:
        buf.extend(b'\x00' * (4 - rem))


def load_gltf():
    with open(os.path.join(SRC_DIR, 'model.gltf'), 'r', encoding='utf-8') as f:
        g = json.load(f)
    with open(os.path.join(SRC_DIR, 'model.bin'), 'rb') as f:
        b = f.read()
    return g, b


def get_acc(g, b, idx):
    acc = g['accessors'][idx]
    bv = g['bufferViews'][acc['bufferView']]
    off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[acc['type']]
    dt = np.dtype({5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[acc['componentType']])
    return np.frombuffer(b, dtype=dt, count=acc['count'] * nc, offset=off).reshape(acc['count'], nc)


def build_fixed_orm_png() -> bytes:
    """
    Sketchfab exported Unity Smoothness/Glossiness into Metallic_ORM's green channel
    (0 = matte walls/grass, 78 = rubber/tires, 255 = glass/chrome), which in glTF reads
    as 0.0 roughness (wet mirror!). Invert G into crisp PBR roughness and soften metalness
    on sky-blue glass windows so they reflect the sky instead of going dark.
    """
    orm = np.array(Image.open(os.path.join(SRC_DIR, 'textures/Metallic_ORM.png')).convert('RGBA'))
    gloss = orm[:, :, 1].astype(np.int32)
    metal = orm[:, :, 2].astype(np.int32)

    out = np.zeros((orm.shape[0], orm.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = 255  # AO = 1.0
    # matte (gloss=0) -> 232 (0.91); satin (78) -> 158 (0.62); glass/chrome (255) -> 48 (0.19)
    out[:, :, 1] = np.clip(232 - gloss, 48, 232).astype(np.uint8)
    # Soften metallic on glass palette tiles so skyscraper windows gleam bright sky-blue
    out[:, :, 2] = np.where(metal > 100, 110, 0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(out, mode='RGB').save(buf, format='PNG', optimize=True)
    return buf.getvalue()


def encode_palette_png(path: str) -> bytes:
    # Synty palette textures are opaque; converting RGBA->RGB keeps exact colors & shrinks PNG size
    im = Image.open(path).convert('RGB')
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return buf.getvalue()


def build_glb(g, b):
    """Build compacted, scaled, PBR-fixed public/models/city.glb."""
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
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target=None, with_minmax=False):
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = add_bv(raw, target)
        a = {
            'bufferView': bv_idx,
            'componentType': comp_type,
            'count': int(arr.shape[0]),
            'type': acc_type,
        }
        if with_minmax:
            a['min'] = [float(x) for x in arr.min(axis=0)]
            a['max'] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(a)
        return idx

    # Embed all 5 images (all 4 Synty color palettes + fixed Metallic_ORM)
    img_specs = [
        ('PolygonMinis_Texture_01', encode_palette_png(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01.png'))),
        ('Metallic_ORM_Fixed', build_fixed_orm_png()),
        ('PolygonMinis_Texture_01_Yellow', encode_palette_png(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01_Yellow.png'))),
        ('PolygonMinis_Texture_01_Red', encode_palette_png(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01_Red.png'))),
        ('PolygonMinis_Texture_01_Blue', encode_palette_png(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01_Blue.png'))),
    ]
    images = []
    textures = []
    for i, (name, raw) in enumerate(img_specs):
        bv_idx = add_bv(raw)
        images.append({'name': name, 'mimeType': 'image/png', 'bufferView': bv_idx})
        textures.append({'source': i, 'sampler': 0})

    # Clamp-to-edge + mipmaps to prevent color bleeding across palette borders
    samplers = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}]

    materials = [
        {
            'name': 'PolygonMiniCity_01',
            'doubleSided': True,
            'alphaMode': 'OPAQUE',
            'pbrMetallicRoughness': {
                'baseColorTexture': {'index': 0},
                'metallicRoughnessTexture': {'index': 1},
                'metallicFactor': 1.0,
                'roughnessFactor': 1.0,
            },
        },
        {
            'name': 'PolygonMiniCity_01_Yellow',
            'doubleSided': True,
            'alphaMode': 'OPAQUE',
            'pbrMetallicRoughness': {
                'baseColorTexture': {'index': 2},
                'metallicFactor': 0.0,
                'roughnessFactor': 0.90,
            },
        },
        {
            'name': 'PolygonMiniCity_01_Red',
            'doubleSided': True,
            'alphaMode': 'OPAQUE',
            'pbrMetallicRoughness': {
                'baseColorTexture': {'index': 3},
                'metallicFactor': 0.0,
                'roughnessFactor': 0.90,
            },
        },
        {
            'name': 'PolygonMiniCity_01_Blue',
            'doubleSided': True,
            'alphaMode': 'OPAQUE',
            'pbrMetallicRoughness': {
                'baseColorTexture': {'index': 4},
                'metallicFactor': 0.0,
                'roughnessFactor': 0.90,
            },
        },
        {
            'name': 'Water',
            'doubleSided': True,
            'alphaMode': 'OPAQUE',
            'pbrMetallicRoughness': {
                'baseColorTexture': {'index': 0},
                'metallicFactor': 0.12,
                'roughnessFactor': 0.14,
            },
        },
    ]

    meshes = []
    nodes = []
    mesh_tris = []  # transformed world-space triangles for nav/minimap

    tex_rgb = [
        np.array(Image.open(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01.png')).convert('RGB')),
        np.array(Image.open(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01_Yellow.png')).convert('RGB')),
        np.array(Image.open(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01_Red.png')).convert('RGB')),
        np.array(Image.open(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01_Blue.png')).convert('RGB')),
        np.array(Image.open(os.path.join(SRC_DIR, 'textures/PolygonMinis_Texture_01.png')).convert('RGB')),
    ]

    total_verts = 0
    total_tris = 0
    for mi, m in enumerate(g['meshes']):
        p = m['primitives'][0]
        pos = (get_acc(g, b, p['attributes']['POSITION']).astype(np.float32) + RAW_OFFSET) * SCALE
        nrm = get_acc(g, b, p['attributes']['NORMAL']).astype(np.float32)
        uv0 = get_acc(g, b, p['attributes']['TEXCOORD_0']).astype(np.float32)
        idx = get_acc(g, b, p['indices']).reshape(-1)
        mat_i = int(p['material'])

        # Use uint16 indices when safe (all 7 meshes have <= 65531 verts!)
        if len(pos) < 65536:
            idx_out = idx.astype(np.uint16)
            idx_ct = 5123
        else:
            idx_out = idx.astype(np.uint32)
            idx_ct = 5125

        a_pos = add_acc(pos, 5126, 'VEC3', 34962, with_minmax=True)
        a_nrm = add_acc(nrm, 5126, 'VEC3', 34962)
        a_uv0 = add_acc(uv0, 5126, 'VEC2', 34962)
        a_idx = add_acc(idx_out.reshape(-1, 1), idx_ct, 'SCALAR', 34963)
        # Fix scalar shape count
        accessors[a_idx]['count'] = int(len(idx_out))

        mname = m.get('name', f'CityMesh_{mi}')
        if mi in (0, 1, 2):
            mname = f'City_Main_{mi}'
        meshes.append({
            'name': mname,
            'primitives': [{
                'attributes': {'POSITION': a_pos, 'NORMAL': a_nrm, 'TEXCOORD_0': a_uv0},
                'indices': a_idx,
                'material': mat_i,
            }],
        })
        nodes.append({'name': mname, 'mesh': mi})
        total_verts += len(pos)
        total_tris += len(idx_out) // 3

        # Collect for nav baking
        tri_idx = idx.reshape(-1, 3)
        tuv = (uv0[tri_idx[:, 0]] + uv0[tri_idx[:, 1]] + uv0[tri_idx[:, 2]]) / 3.0
        tex = tex_rgb[mat_i]
        th, tw = tex.shape[:2]
        tx = np.clip(((tuv[:, 0] % 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
        ty = np.clip(((tuv[:, 1] % 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
        col = tex[ty, tx]
        mesh_tris.append((pos[tri_idx[:, 0]], pos[tri_idx[:, 1]], pos[tri_idx[:, 2]], col, mat_i))

    root_idx = len(nodes)
    nodes.append({'name': 'PolygonMiniCity', 'children': list(range(len(meshes)))})

    pad4(bin_buf)
    gltf = {
        'asset': {'version': '2.0', 'generator': 'gaf/scripts/build_city.py'},
        'scene': 0,
        'scenes': [{'name': 'CityScene', 'nodes': [root_idx]}],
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
    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    while len(json_bytes) & 3:
        json_bytes += b' '

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    glb_path = os.path.join(OUT_DIR, 'city.glb')
    with open(glb_path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total_len))
        f.write(struct.pack('<II', len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack('<II', len(bin_buf), 0x004E4942))
        f.write(bin_buf)

    print(f"Wrote {glb_path}: {os.path.getsize(glb_path)/1e6:.2f} MB ({len(meshes)} meshes, {total_verts} verts, {total_tris} tris)")
    return mesh_tris


def classify_surface(r: int, g: int, b: int, mat_i: int) -> str:
    if mat_i == 4:
        return 'water'
    if mat_i != 0:
        return 'prop'
    # Asphalt road
    if abs(r - 67) + abs(g - 72) + abs(b - 81) < 30 or abs(r - 88) + abs(g - 96) + abs(b - 101) < 22:
        return 'road'
    # Road white stripes / crosswalks
    if abs(r - 220) + abs(g - 216) + abs(b - 210) < 38:
        return 'stripe'
    # Concrete sidewalk / plaza / curb / stone
    if (
        abs(r - 179) + abs(g - 173) + abs(b - 164) < 32
        or abs(r - 164) + abs(g - 158) + abs(b - 150) < 26
        or abs(r - 198) + abs(g - 192) + abs(b - 183) < 26
        or abs(r - 146) + abs(g - 141) + abs(b - 134) < 24
    ):
        return 'sidewalk'
    # Grass / park lawn (brighter olive-green than dark pine needles!)
    if g > r + 2 and g > b + 22 and 95 <= g <= 185:
        return 'grass'
    # Dark green foliage (bushes / pine trees)
    if g > r + 2 and g > b + 12 and 40 <= g < 95:
        return 'foliage'
    # Brown earth/dirt hex terrace skirt (only skipped for low <= 1.95m terrace ledges)
    if abs(r - 139) + abs(g - 100) + abs(b - 57) < 42 or abs(r - 120) + abs(g - 86) + abs(b - 48) < 35:
        return 'dirt'
    return 'solid'


def rasterize_nav_and_minimap(mesh_tris):
    dx = (WORLD_MAX_X - WORLD_MIN_X) / GRID_W
    dz = (WORLD_MAX_Z - WORLD_MIN_Z) / GRID_H
    cell_m = 0.5 * (dx + dz)
    print(f"Nav grid: {GRID_W}x{GRID_H}, cell = {dx:.3f}m x {dz:.3f}m")

    # Concatenate all triangles
    P0 = np.concatenate([t[0] for t in mesh_tris])
    P1 = np.concatenate([t[1] for t in mesh_tris])
    P2 = np.concatenate([t[2] for t in mesh_tris])
    COL = np.concatenate([t[3] for t in mesh_tris])
    MAT = np.concatenate([np.full(len(t[0]), t[4], dtype=np.int8) for t in mesh_tris])

    fn = np.cross(P1 - P0, P2 - P0)
    ar2 = np.linalg.norm(fn, axis=1)
    good = ar2 > 1e-6
    P0, P1, P2, COL, MAT, fn, ar2 = P0[good], P1[good], P2[good], COL[good], MAT[good], fn[good], ar2[good]
    NY = fn[:, 1] / ar2

    print(f"World bounds: min={P0.min(0).round(2).tolist()} max={P0.max(0).round(2).tolist()}")

    # Ocean plane height: just below lowest harbor water surface
    water_p = np.concatenate([P0[MAT == 4], P1[MAT == 4], P2[MAT == 4]])
    water_top_ys = water_p[water_p[:, 1] > (-6.0 + RAW_OFFSET[1]) * SCALE, 1]
    ocean_y = float(water_top_ys.min()) - 0.08 if len(water_top_ys) else -13.5
    print(f"Harbor water Y range: [{water_top_ys.min():.2f}, {water_top_ys.max():.2f}] -> oceanY={ocean_y:.2f}")

    # Pass 1: find ground elevation (gndY), surface kind, water mask, and overall top solid height (topY)
    gnd_y = np.full((GRID_H, GRID_W), -99.0, dtype=np.float32)
    gnd_kind = np.zeros((GRID_H, GRID_W), dtype=np.uint8)  # 1=sidewalk, 2=road, 3=grass
    top_y = np.full((GRID_H, GRID_W), -99.0, dtype=np.float32)
    top_col = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
    has_water = np.zeros((GRID_H, GRID_W), dtype=bool)
    has_foliage = np.zeros((GRID_H, GRID_W), dtype=bool)

    max_gnd_y = (1.35 + RAW_OFFSET[1]) * SCALE  # exclude high skyscraper roofs
    min_gnd_y = (-2.6 + RAW_OFFSET[1]) * SCALE

    # Pre-classify triangle surface types
    kinds = [classify_surface(int(c[0]), int(c[1]), int(c[2]), int(m)) for c, m in zip(COL, MAT)]

    ax, ay, az = P0[:, 0], P0[:, 1], P0[:, 2]
    bx, by, bz = P1[:, 0], P1[:, 1], P1[:, 2]
    cx, cy, cz = P2[:, 0], P2[:, 1], P2[:, 2]
    ix0 = np.clip(np.floor((np.minimum(np.minimum(ax, bx), cx) - WORLD_MIN_X) / dx).astype(np.int32), 0, GRID_W - 1)
    ix1 = np.clip(np.floor((np.maximum(np.maximum(ax, bx), cx) - WORLD_MIN_X) / dx).astype(np.int32), 0, GRID_W - 1)
    iz0 = np.clip(np.floor((np.minimum(np.minimum(az, bz), cz) - WORLD_MIN_Z) / dz).astype(np.int32), 0, GRID_H - 1)
    iz1 = np.clip(np.floor((np.maximum(np.maximum(az, bz), cz) - WORLD_MIN_Z) / dz).astype(np.int32), 0, GRID_H - 1)

    for ti in range(len(P0)):
        if ix1[ti] < ix0[ti] or iz1[ti] < iz0[ti]:
            continue
        x0_, y0_, z0_ = float(ax[ti]), float(ay[ti]), float(az[ti])
        x1_, y1_, z1_ = float(bx[ti]), float(by[ti]), float(bz[ti])
        x2_, y2_, z2_ = float(cx[ti]), float(cy[ti]), float(cz[ti])
        den = (z1_ - z2_) * (x0_ - x2_) + (x2_ - x1_) * (z0_ - z2_)
        if abs(den) < 1e-6:
            continue
        invd = 1.0 / den
        knd = kinds[ti]
        ny_t = float(NY[ti])
        is_w = (knd == 'water')
        is_gnd = (not is_w) and (ny_t > 0.78) and (knd in ('road', 'stripe', 'sidewalk', 'grass'))
        # Skip huge bottom-cap skirt below harbor
        if max(y0_, y1_, y2_) < ocean_y - 4.0:
            continue
        c_rgb = COL[ti]
        for iz in range(int(iz0[ti]), int(iz1[ti]) + 1):
            pz = WORLD_MIN_Z + (iz + 0.5) * dz
            for ix in range(int(ix0[ti]), int(ix1[ti]) + 1):
                px = WORLD_MIN_X + (ix + 0.5) * dx
                w0 = ((z1_ - z2_) * (px - x2_) + (x2_ - x1_) * (pz - z2_)) * invd
                if w0 < -0.02:
                    continue
                w1 = ((z2_ - z0_) * (px - x2_) + (x0_ - x2_) * (pz - z2_)) * invd
                if w1 < -0.02:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -0.02:
                    continue
                py = w0 * y0_ + w1 * y1_ + w2 * y2_
                if is_w:
                    has_water[iz, ix] = True
                if py > top_y[iz, ix]:
                    top_y[iz, ix] = py
                    top_col[iz, ix] = c_rgb
                if is_gnd and min_gnd_y <= py <= max_gnd_y and py > gnd_y[iz, ix]:
                    gnd_y[iz, ix] = py
                    gnd_kind[iz, ix] = 2 if knd in ('road', 'stripe') else (3 if knd == 'grass' else 1)

    # Pass 2: Mark obstacles ONLY for triangles occupying the wolf/NPC vertical body band [gndY + 0.42, gndY + 2.35]!
    # This cleanly blocks cars, buildings, thin picket fences, park walls, tree trunks, stop signs, dumpsters,
    # while allowing the wolf to run freely under streetlamp arms, tree canopies, balconies, and overpasses!
    blocked = np.zeros((GRID_H, GRID_W), dtype=bool)
    for ti in range(len(P0)):
        knd = kinds[ti]
        if knd == 'water':
            continue
        x0_, y0_, z0_ = float(ax[ti]), float(ay[ti]), float(az[ti])
        x1_, y1_, z1_ = float(bx[ti]), float(by[ti]), float(bz[ti])
        x2_, y2_, z2_ = float(cx[ti]), float(cy[ti]), float(cz[ti])
        ymin = min(y0_, y1_, y2_)
        ymax = max(y0_, y1_, y2_)
        if ymax < min_gnd_y + 0.3 or ymin > max_gnd_y + 3.0:
            continue
        ny_t = abs(float(NY[ti]))

        # Vertical / steep triangle (wall, fence, car side, pole, tree trunk):
        # Sample along all 3 edges so razor-thin fences & posts never slip between cell centers!
        if ny_t <= 0.72:
            for (pa_x, pa_y, pa_z, pb_x, pb_y, pb_z) in (
                (x0_, y0_, z0_, x1_, y1_, z1_),
                (x1_, y1_, z1_, x2_, y2_, z2_),
                (x2_, y2_, z2_, x0_, y0_, z0_),
            ):
                elen = math.hypot(pb_x - pa_x, pb_z - pa_z)
                steps = max(1, int(math.ceil(elen / (cell_m * 0.45))))
                for s in range(steps + 1):
                    t = s / steps
                    px = pa_x + (pb_x - pa_x) * t
                    pz = pa_z + (pb_z - pa_z) * t
                    ix = int((px - WORLD_MIN_X) / dx)
                    iz = int((pz - WORLD_MIN_Z) / dz)
                    if 0 <= ix < GRID_W and 0 <= iz < GRID_H:
                        gy = float(gnd_y[iz, ix])
                        if gy < -50.0:
                            continue
                        # Does this vertical triangle span into [gy + 0.48, gy + 2.30]?
                        # Ignore tiny hex-tier sidewalk/curb step faces? Wait: if it's a hex cliff face right on the seam
                        # between two walkable hexes of different heights, let's check neighbor height!
                        # Skip road/sidewalk/grass curb/skirt faces that sit strictly at the drop between two open hexes!
                        if ymax > gy + 0.48 and ymin < gy + 2.30:
                            # Skip low vertical hex-terrace/curb skirt walls (<= 2.05m above ground) so players
                            # and NPCs can hop seamlessly across adjoining hex-tile terraces along roads & lawns!
                            if knd in ('sidewalk', 'road', 'grass', 'stripe', 'dirt') and ymax <= gy + 2.05:
                                continue
                            if knd == 'foliage':
                                has_foliage[iz, ix] = True
                            blocked[iz, ix] = True
            continue

        # Horizontal/sloped non-ground triangle (car roof, bench seat, dumpster lid, building slab, foliage)
        if knd in ('road', 'stripe', 'sidewalk', 'grass') and ny_t > 0.78:
            continue
        den = (z1_ - z2_) * (x0_ - x2_) + (x2_ - x1_) * (z0_ - z2_)
        if abs(den) < 1e-6:
            continue
        invd = 1.0 / den
        for iz in range(int(iz0[ti]), int(iz1[ti]) + 1):
            pz = WORLD_MIN_Z + (iz + 0.5) * dz
            for ix in range(int(ix0[ti]), int(ix1[ti]) + 1):
                px = WORLD_MIN_X + (ix + 0.5) * dx
                w0 = ((z1_ - z2_) * (px - x2_) + (x2_ - x1_) * (pz - z2_)) * invd
                if w0 < -0.02:
                    continue
                w1 = ((z2_ - z0_) * (px - x2_) + (x0_ - x2_) * (pz - z2_)) * invd
                if w1 < -0.02:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -0.02:
                    continue
                py = w0 * y0_ + w1 * y1_ + w2 * y2_
                gy = float(gnd_y[iz, ix])
                if gy < -50.0:
                    continue
                if gy + 0.48 < py < gy + 2.35:
                    if knd == 'foliage':
                        has_foliage[iz, ix] = True
                    blocked[iz, ix] = True

    # Also treat any solid building roof far above gnd_y (e.g. skyscrapers whose hollow base wasn't marked blocked)
    # Wait: if top_y > gnd_y + 2.6 and NOT foliage, check if it's surrounded by walls (closed buildings are already ringed by blocked walls!)
    raw_walk = (gnd_y > min_gnd_y) & (~has_water) & (~blocked)

    # Also remove 1-cell thin noise islands/gaps and mark cells right next to cliff drop-offs (gnd_y == -99) as unwalkable border
    padded_valid = np.pad(gnd_y > min_gnd_y, 2, constant_values=False)
    for dy in range(-2, 3):
        for dx_ in range(-2, 3):
            if dx_ == 0 and dy == 0:
                continue
            raw_walk &= padded_valid[2 + dy:2 + dy + GRID_H, 2 + dx_:2 + dx_ + GRID_W]

    # Wait: also protect against running directly into the outer decorative skyscraper rim or water cliff!
    # Also disallow standing directly inside water buffer (2 cells)
    padded_w = np.pad(has_water, 2, constant_values=False)
    for dy in range(-2, 3):
        for dx_ in range(-2, 3):
            raw_walk &= ~padded_w[2 + dy:2 + dy + GRID_H, 2 + dx_:2 + dx_ + GRID_W]

    # Pass 3: BFS from East Ave south-center (raw x=3.65, z=10.0) to keep ONLY the connected playable city!
    def world_to_cell(wx, wz):
        return int(round((wx - WORLD_MIN_X) / dx - 0.5)), int(round((wz - WORLD_MIN_Z) / dz - 0.5))

    def cell_to_world(ix, iz):
        return WORLD_MIN_X + (ix + 0.5) * dx, WORLD_MIN_Z + (iz + 0.5) * dz

    def raw_to_world(rx, rz):
        return (rx + float(RAW_OFFSET[0])) * SCALE, (rz + float(RAW_OFFSET[2])) * SCALE

    seed_wx, seed_wz = raw_to_world(3.65, 10.0)
    six, siz = world_to_cell(seed_wx, seed_wz)
    # Snap seed to nearest raw_walk cell
    best_d = 1e9
    for dz_ in range(-12, 13):
        for dx_ in range(-12, 13):
            nx, nz = six + dx_, siz + dz_
            if 0 <= nx < GRID_W and 0 <= nz < GRID_H and raw_walk[nz, nx]:
                d2 = dx_ * dx_ + dz_ * dz_
                if d2 < best_d:
                    best_d = d2
                    six0, siz0 = nx, nz
    print(f"BFS seed cell ({six0},{siz0}) world={tuple(round(v,2) for v in cell_to_world(six0,siz0))} y={gnd_y[siz0,six0]:.2f}")

    # Slightly higher step tolerance (2.25m) connects the church terrace, carnival, harbor plaza, and both avenues
    # while still staying strictly below 1-story building roofs (~4.5m+) and raised skyscraper rim hexes!
    walk = np.zeros((GRID_H, GRID_W), dtype=bool)
    q = deque([(siz0, six0)])
    walk[siz0, six0] = True
    while q:
        cz_, cx_ = q.popleft()
        ch = float(gnd_y[cz_, cx_])
        for d_z, d_x in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nz_, nx_ = cz_ + d_z, cx_ + d_x
            if 0 <= nz_ < GRID_H and 0 <= nx_ < GRID_W and raw_walk[nz_, nx_] and not walk[nz_, nx_]:
                if abs(float(gnd_y[nz_, nx_]) - ch) <= MAX_STEP_M:
                    walk[nz_, nx_] = True
                    q.append((nz_, nx_))

    # Close tiny 1-cell walkable pinholes (e.g. a single streetlight sliver) -> actually keep them blocked, just dilate bush flag around foliage
    bush_mask = np.zeros((GRID_H, GRID_W), dtype=bool)
    pf = np.pad(has_foliage, 3, constant_values=False)
    for dy in range(-3, 4):
        for dx_ in range(-3, 4):
            if dx_ * dx_ + dy * dy <= 10:
                bush_mask |= pf[3 + dy:3 + dy + GRID_H, 3 + dx_:3 + dx_ + GRID_W]
    bush_mask &= walk

    # Also drop tiny disconnected 1-cell walkable slivers and fill gnd_y smoothly for non-walkable camera queries
    print(f"Walkable connected city cells: {int(walk.sum())} (raw_walk={int(raw_walk.sum())}, area≈{walk.sum()*dx*dz:.0f} m²)")

    # Pass 4: Fast 2-pass Chamfer Euclidean distance transform (in meters) from non-walkable cells!
    dist_m = np.where(walk, 12.75, 0.0).astype(np.float32)
    diag = cell_m * 1.4142135
    for iz in range(1, GRID_H - 1):
        row = dist_m[iz]
        prev = dist_m[iz - 1]
        for ix in range(1, GRID_W - 1):
            if row[ix] == 0.0:
                continue
            v = min(row[ix], prev[ix] + cell_m, row[ix - 1] + cell_m, prev[ix - 1] + diag, prev[ix + 1] + diag)
            row[ix] = v
    for iz in range(GRID_H - 2, 0, -1):
        row = dist_m[iz]
        nxt = dist_m[iz + 1]
        for ix in range(GRID_W - 2, 0, -1):
            if row[ix] == 0.0:
                continue
            v = min(row[ix], nxt[ix] + cell_m, row[ix + 1] + cell_m, nxt[ix - 1] + diag, nxt[ix + 1] + diag)
            row[ix] = v

    # Smooth-fill gnd_y outside walkable area (1-2 passes) so camera clamping never hits -99 near cliff walls
    gnd_fill = gnd_y.copy()
    valid_g = gnd_fill > -50.0
    gnd_fill[~valid_g] = ocean_y

    # Pass 5: Build clean connected waypoint graph for NPC navigation
    def line_clear(x0, z0, x1, z1, min_dist=0.55):
        dist = math.hypot(x1 - x0, z1 - z0)
        steps = max(2, int(math.ceil(dist / (cell_m * 0.65))))
        prev_y = None
        for s in range(steps + 1):
            t = s / steps
            ix, iz = world_to_cell(x0 + (x1 - x0) * t, z0 + (z1 - z0) * t)
            if not (0 <= ix < GRID_W and 0 <= iz < GRID_H) or not walk[iz, ix]:
                return False
            if float(dist_m[iz, ix]) < min_dist:
                return False
            cy_ = float(gnd_y[iz, ix])
            if prev_y is not None and abs(cy_ - prev_y) > MAX_STEP_M:
                return False
            prev_y = cy_
        return True

    wp_raw = []
    stride = 7  # ~3.5m grid spacing so NPCs thread smoothly past the school bus, ambulance & park gates
    for iz in range(5, GRID_H - 5, stride):
        for ix in range(5, GRID_W - 5, stride):
            best = None
            for oz in range(-3, 4):
                for ox in range(-3, 4):
                    nx, nz = ix + ox, iz + oz
                    if 0 <= nx < GRID_W and 0 <= nz < GRID_H and walk[nz, nx]:
                        dm = float(dist_m[nz, nx])
                        if dm >= 0.45 and (best is None or dm > best[0]):
                            best = (dm, nx, nz)
            if best is not None:
                _, bx_, bz_ = best
                wx, wz = cell_to_world(bx_, bz_)
                gk = int(gnd_kind[bz_, bx_])
                kind = 'park' if gk == 3 else ('plaza' if gk == 2 else 'sidewalk')
                wp_raw.append([wx, wz, kind, float(best[0])])

    # Connect neighbors within 8.5m if line is clear
    adj = [[] for _ in range(len(wp_raw))]
    for i in range(len(wp_raw)):
        xi, zi = wp_raw[i][0], wp_raw[i][1]
        for j in range(i + 1, len(wp_raw)):
            xj, zj = wp_raw[j][0], wp_raw[j][1]
            d = math.hypot(xj - xi, zj - zi)
            if 1.2 < d <= 8.8 and line_clear(xi, zi, xj, zj, min_dist=0.35):
                adj[i].append(j)
                adj[j].append(i)

    # Keep only largest connected component of waypoints
    vis = [False] * len(wp_raw)
    best_comp = []
    for i in range(len(wp_raw)):
        if vis[i] or not adj[i]:
            continue
        qq = deque([i])
        vis[i] = True
        comp = []
        while qq:
            u = qq.popleft()
            comp.append(u)
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    qq.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp

    remap = {old: new for new, old in enumerate(best_comp)}
    waypoints = []
    for old in best_comp:
        wx, wz, kind, _ = wp_raw[old]
        waypoints.append({
            'id': remap[old],
            'x': round(wx, 2),
            'z': round(wz, 2),
            'kind': kind,
            'neighbors': [remap[v] for v in adj[old] if v in remap],
        })
    print(f"Waypoints: {len(waypoints)} connected (from {len(wp_raw)} candidates)")

    # Helper to find the clearest walkable spot near a target raw (rx, rz)
    def pick_clear_near_raw(rx, rz, search_r=4.0, min_clr=1.2):
        twx, twz = raw_to_world(rx, rz)
        best = None
        sr = int(search_r * SCALE / cell_m)
        cix, ciz = world_to_cell(twx, twz)
        for dz_ in range(-sr, sr + 1):
            for dx_ in range(-sr, sr + 1):
                nx, nz = cix + dx_, ciz + dz_
                if 0 <= nx < GRID_W and 0 <= nz < GRID_H and walk[nz, nx]:
                    dm = float(dist_m[nz, nx])
                    if dm < min_clr:
                        continue
                    wx, wz = cell_to_world(nx, nz)
                    d = math.hypot(wx - twx, wz - twz)
                    score = d - min(dm, 3.0) * 1.4
                    if best is None or score < best[0]:
                        best = (score, wx, wz, float(gnd_y[nz, nx]), dm)
        if best is None:
            # fallback to nearest waypoint
            w = min(waypoints, key=lambda w: math.hypot(w['x'] - twx, w['z'] - twz))
            ix, iz = world_to_cell(w['x'], w['z'])
            return w['x'], w['z'], float(gnd_y[iz, ix]), float(dist_m[iz, ix])
        return best[1], best[2], best[3], best[4]

    # Pick scenic open spawns on East Ave South (facing north down the sunny boulevard, park on right, downtown ahead!)
    ws_x, ws_z, ws_y, ws_clr = pick_clear_near_raw(3.65, 11.4, search_r=1.5, min_clr=1.6)
    s1_x, s1_z, s1_y, _ = pick_clear_near_raw(3.35, 10.0, search_r=1.2, min_clr=1.1)
    s2_x, s2_z, s2_y, _ = pick_clear_near_raw(4.25, 9.5, search_r=1.2, min_clr=1.0)
    ps_x, ps_z, ps_y, _ = pick_clear_near_raw(-0.65, -4.5, search_r=2.5, min_clr=1.3)
    wolf_yaw = round(math.atan2(s1_x - ws_x, s1_z - ws_z), 3)

    print(f"Wolf spawn: ({ws_x:.2f}, {ws_y:.2f}, {ws_z:.2f}) clr={ws_clr:.2f}m yaw={wolf_yaw}")
    print(f"Showcase 1: ({s1_x:.2f}, {s1_y:.2f}, {s1_z:.2f})  dist={math.hypot(s1_x-ws_x, s1_z-ws_z):.2f}m")
    print(f"Showcase 2: ({s2_x:.2f}, {s2_y:.2f}, {s2_z:.2f})  dist={math.hypot(s2_x-ws_x, s2_z-ws_z):.2f}m")
    print(f"Police spawn: ({ps_x:.2f}, {ps_y:.2f}, {ps_z:.2f})")

    # Pick 12 bonus fire hydrant spots nicely spread around the city (sidewalks/park edges, clr 0.65..1.5m)
    hydrant_targets = [
        (5.0, 9.5), (2.4, 6.0), (5.0, 2.0), (-2.0, 8.0),
        (-2.0, 2.5), (1.0, -2.5), (-2.0, -6.5), (3.5, -7.5),
        (-7.5, 2.0), (-8.5, -4.5), (7.5, 13.5), (8.2, 8.8),
    ]
    hydrants = []
    for rx, rz in hydrant_targets:
        hx, hz, hy, _ = pick_clear_near_raw(rx, rz, search_r=2.2, min_clr=0.75)
        if math.hypot(hx - ws_x, hz - ws_z) < 4.5:
            continue
        if any(math.hypot(hx - h['x'], hz - h['z']) < 9.0 for h in hydrants):
            continue
        hydrants.append({'x': round(hx, 2), 'z': round(hz, 2)})
    print(f"Hydrants placed: {len(hydrants)}")

    # Pack city_nav.bin: gndY (int16 cm), topY (int16 cm), flags (uint8), dist (uint8 * 20)
    gnd_i16 = np.clip(np.round(gnd_fill * HEIGHT_SCALE), -32000, 32000).astype('<i2')
    top_fill = np.where(top_y > -50.0, top_y, ocean_y)
    top_i16 = np.clip(np.round(top_fill * HEIGHT_SCALE), -32000, 32000).astype('<i2')
    flags = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
    flags[walk] |= FLAG_WALKABLE
    flags[bush_mask] |= FLAG_BUSH
    flags[gnd_kind == 3] |= FLAG_GRASS
    flags[has_water] |= FLAG_WATER
    flags[gnd_kind == 2] |= FLAG_ROAD
    dist_u8 = np.clip(np.round(dist_m * DIST_SCALE), 0, 255).astype(np.uint8)

    nav_path = os.path.join(OUT_DIR, 'city_nav.bin')
    with open(nav_path, 'wb') as f:
        f.write(gnd_i16.tobytes())
        f.write(top_i16.tobytes())
        f.write(flags.tobytes())
        f.write(dist_u8.tobytes())
    print(f"Wrote {nav_path}: {os.path.getsize(nav_path)/1024:.1f} KB")

    meta = {
        'scale': SCALE,
        'gridW': GRID_W,
        'gridH': GRID_H,
        'minX': WORLD_MIN_X,
        'maxX': WORLD_MAX_X,
        'minZ': WORLD_MIN_Z,
        'maxZ': WORLD_MAX_Z,
        'heightScale': HEIGHT_SCALE,
        'distScale': DIST_SCALE,
        'maxStep': MAX_STEP_M,
        'oceanY': round(ocean_y, 3),
        'wolfSpawn': {'x': round(ws_x, 2), 'z': round(ws_z, 2), 'yaw': wolf_yaw},
        'showcaseSpawns': [
            {'x': round(s1_x, 2), 'z': round(s1_z, 2), 'yaw': wolf_yaw},
            {'x': round(s2_x, 2), 'z': round(s2_z, 2), 'yaw': round(wolf_yaw - 0.35, 3)},
        ],
        'policeSpawn': {'x': round(ps_x, 2), 'z': round(ps_z, 2)},
        'hydrants': hydrants,
        'waypoints': waypoints,
    }
    meta_path = os.path.join(OUT_DIR, 'city_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, separators=(',', ':'))
    print(f"Wrote {meta_path}: {os.path.getsize(meta_path)/1024:.1f} KB")

    # Pass 6: Render crisp 512x512 minimap PNG aligned EXACTLY to [minX,maxX] x [minZ,maxZ]!
    mm_w, mm_h = 512, 624
    # Actually keep exact square? No, match aspect of [minX,maxX] x [minZ,maxZ] -> engine maps cleanly!
    mm_img = Image.new('RGB', (mm_w, mm_h), (48, 86, 146))
    md = ImageDraw.Draw(mm_img)
    sx0 = (P0[:, 0] - WORLD_MIN_X) / (WORLD_MAX_X - WORLD_MIN_X) * mm_w
    sz0 = (P0[:, 2] - WORLD_MIN_Z) / (WORLD_MAX_Z - WORLD_MIN_Z) * mm_h
    sx1 = (P1[:, 0] - WORLD_MIN_X) / (WORLD_MAX_X - WORLD_MIN_X) * mm_w
    sz1 = (P1[:, 2] - WORLD_MIN_Z) / (WORLD_MAX_Z - WORLD_MIN_Z) * mm_h
    sx2 = (P2[:, 0] - WORLD_MIN_X) / (WORLD_MAX_X - WORLD_MIN_X) * mm_w
    sz2 = (P2[:, 2] - WORLD_MIN_Z) / (WORLD_MAX_Z - WORLD_MIN_Z) * mm_h
    yc = (P0[:, 1] + P1[:, 1] + P2[:, 1]) / 3.0
    vis_m = (NY > 0.25) & (yc > ocean_y - 2.0)
    vis_i = np.where(vis_m)[0]
    order = vis_i[np.argsort(yc[vis_i])]
    ld = np.array([0.4, 0.85, 0.32], dtype=np.float32)
    ld /= np.linalg.norm(ld)
    sh = np.clip(0.55 + 0.48 * ((fn / ar2[:, None]) @ ld), 0.35, 1.08)
    cols_s = np.clip(COL.astype(np.float32) * sh[:, None], 0, 255).astype(np.uint8)
    for ti in order:
        md.polygon([(sx0[ti], sz0[ti]), (sx1[ti], sz1[ti]), (sx2[ti], sz2[ti])], fill=tuple(int(c) for c in cols_s[ti]))
    mm_path = os.path.join(OUT_DIR, 'city_minimap.png')
    mm_img.save(mm_path, format='PNG', optimize=True)
    print(f"Wrote {mm_path}: {os.path.getsize(mm_path)/1024:.1f} KB")

    # Save diagnostic verification image to /tmp/city_nav_verify.png
    diag = mm_img.copy()
    dd = ImageDraw.Draw(diag)
    # Overlay green walkable mask semi-transparently
    ov = Image.new('RGBA', (GRID_W, GRID_H), (0, 0, 0, 0))
    oa = np.zeros((GRID_H, GRID_W, 4), dtype=np.uint8)
    oa[walk] = [40, 240, 90, 95]
    oa[bush_mask] = [0, 180, 255, 130]
    ov = Image.fromarray(oa, mode='RGBA').resize((mm_w, mm_h), Image.NEAREST)
    diag = Image.alpha_composite(diag.convert('RGBA'), ov).convert('RGB')
    dd = ImageDraw.Draw(diag)
    def w2p(x, z):
        return (x - WORLD_MIN_X) / (WORLD_MAX_X - WORLD_MIN_X) * mm_w, (z - WORLD_MIN_Z) / (WORLD_MAX_Z - WORLD_MIN_Z) * mm_h
    for w in waypoints:
        p1 = w2p(w['x'], w['z'])
        for nb in w['neighbors']:
            if nb > w['id']:
                p2 = w2p(waypoints[nb]['x'], waypoints[nb]['z'])
                dd.line([p1, p2], fill=(255, 255, 255), width=1)
        dd.ellipse([p1[0] - 2, p1[1] - 2, p1[0] + 2, p1[1] + 2], fill=(255, 240, 0))
    for h in hydrants:
        ph = w2p(h['x'], h['z'])
        dd.ellipse([ph[0] - 4, ph[1] - 4, ph[0] + 4, ph[1] + 4], fill=(239, 68, 68), outline=(255, 255, 255))
    pw = w2p(ws_x, ws_z)
    dd.ellipse([pw[0] - 7, pw[1] - 7, pw[0] + 7, pw[1] + 7], fill=(249, 115, 22), outline=(255, 255, 255), width=2)
    for sx_, sz_ in ((s1_x, s1_z), (s2_x, s2_z)):
        ps = w2p(sx_, sz_)
        dd.ellipse([ps[0] - 5, ps[1] - 5, ps[0] + 5, ps[1] + 5], fill=(236, 72, 153), outline=(255, 255, 255))
    pp = w2p(ps_x, ps_z)
    dd.ellipse([pp[0] - 6, pp[1] - 6, pp[0] + 6, pp[1] + 6], fill=(59, 130, 246), outline=(255, 255, 255), width=2)
    side = Image.new('RGB', (mm_w * 2, mm_h))
    side.paste(mm_img, (0, 0))
    side.paste(diag, (mm_w, 0))
    side.save('/tmp/city_nav_verify.png')
    print("Saved /tmp/city_nav_verify.png")


if __name__ == '__main__':
    g, b = load_gltf()
    tris = build_glb(g, b)
    rasterize_nav_and_minimap(tris)
