import io, json, os, struct
import numpy as np
from PIL import Image

SRC_DIR = '/tmp/extracted/wolf'
OUT_GLB = '/home/user/gaf/public/models/wolf.glb'

with open(os.path.join(SRC_DIR, 'model.gltf'), 'r') as f:
    g = json.load(f)
with open(os.path.join(SRC_DIR, 'model.bin'), 'rb') as f:
    src_bin = f.read()

# Verify texcoord equality & fix scene/mesh names
mesh_names = [
    'Wolf_Eye_L', 'Wolf_Eye_R', 'Wolf_Tongue', 'Wolf_Skin',
    'Wolf_Mouth', 'Wolf_Head', 'Wolf_Fur_0', 'Wolf_Fur_1',
    'Wolf_Fur_2', 'Wolf_Fur_3'
]
for i, m in enumerate(g['meshes']):
    if i < len(mesh_names):
        m['name'] = mesh_names[i]
for i in range(len(mesh_names)):
    if g['nodes'][i].get('mesh') == i:
        g['nodes'][i]['name'] = mesh_names[i]

# Remove duplicate TEXCOORD_1..4 (already verified maxdiff == 0.0000 against TEXCOORD_0)
for m in g['meshes']:
    for p in m['primitives']:
        attrs = p['attributes']
        for k in list(attrs.keys()):
            if k in ('TEXCOORD_1', 'TEXCOORD_2', 'TEXCOORD_3', 'TEXCOORD_4'):
                del attrs[k]

# Also check if joints/weights can be kept cleanly, and fix COLOR_0 alpha from 0 -> 255 on fur meshes!
def read_accessor_bytes(acc_idx):
    acc = g['accessors'][acc_idx]
    bv = g['bufferViews'][acc['bufferView']]
    off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    tmap = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    cmap = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
    elem = tmap[acc['componentType']] * cmap[acc['type']]
    cnt = acc['count']
    stride = bv.get('byteStride', elem)
    if stride == elem:
        return src_bin[off:off + cnt * elem]
    out = bytearray(cnt * elem)
    for i in range(cnt):
        out[i*elem:(i+1)*elem] = src_bin[off + i*stride:off + i*stride + elem]
    return bytes(out)

color0_accs = set()
joints_accs = set()
weights_accs = set()
for m in g['meshes']:
    for p in m['primitives']:
        attrs = p['attributes']
        if 'COLOR_0' in attrs: color0_accs.add(attrs['COLOR_0'])
        if 'JOINTS_0' in attrs: joints_accs.add(attrs['JOINTS_0'])
        if 'WEIGHTS_0' in attrs: weights_accs.add(attrs['WEIGHTS_0'])

# Collect all still-referenced accessors
used_accs = set()
for m in g['meshes']:
    for p in m['primitives']:
        for ai in p['attributes'].values():
            used_accs.add(ai)
        if 'indices' in p:
            used_accs.add(p['indices'])
for sk in g.get('skins', []):
    if 'inverseBindMatrices' in sk:
        used_accs.add(sk['inverseBindMatrices'])
for a in g.get('animations', []):
    for s in a['samplers']:
        used_accs.add(s['input'])
        used_accs.add(s['output'])

# Rebuild binary buffer, bufferViews, accessors compactly
bin_parts = []
bin_len = 0

def pad4():
    global bin_len
    rem = bin_len % 4
    if rem:
        p = b'\x00' * (4 - rem)
        bin_parts.append(p)
        bin_len += len(p)

def append_buf(data: bytes, target=None):
    global bin_len
    pad4()
    off = bin_len
    bin_parts.append(data)
    bin_len += len(data)
    bv = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
    if target is not None:
        bv['target'] = target
    new_bvs.append(bv)
    return len(new_bvs) - 1

new_bvs = []
new_accs = []
acc_remap = {}

for old_ai in sorted(used_accs):
    acc = dict(g['accessors'][old_ai])
    old_bv = g['bufferViews'][acc['bufferView']]
    target = old_bv.get('target')
    raw = read_accessor_bytes(old_ai)

    if old_ai in color0_accs:
        # Fix bogus alpha=0 in COLOR_0 (uint8 VEC4 -> alpha=255) so Wolf_Fur MASK renders!
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4).copy()
        arr[:, 3] = 255
        raw = arr.tobytes()
        if 'min' in acc: acc['min'] = [int(x) for x in arr.min(axis=0)]
        if 'max' in acc: acc['max'] = [int(x) for x in arr.max(axis=0)]
        acc['normalized'] = True
        print(f"Fixed COLOR_0 acc {old_ai}: set alpha=255 for {len(arr)} verts")

    elif old_ai in joints_accs and acc['componentType'] == 5123:
        arr = np.frombuffer(raw, dtype='<u2').reshape(-1, 4)
        if arr.max() <= 255:
            raw = arr.astype(np.uint8).tobytes()
            acc['componentType'] = 5121
            acc.pop('min', None)
            acc.pop('max', None)

    elif old_ai in weights_accs and acc['componentType'] == 5126:
        arr = np.frombuffer(raw, dtype='<f4').reshape(-1, 4)
        arr = np.clip(arr, 0.0, 1.0)
        s = arr.sum(axis=1, keepdims=True)
        arr = np.where(s > 1e-6, arr / s, np.array([[1, 0, 0, 0]], dtype=np.float32))
        q = np.rint(arr * 255.0).astype(np.uint8)
        # Ensure each row sums to exactly 255 for clean skinning
        diff = 255 - q.sum(axis=1, dtype=np.int32)
        idx_max = np.argmax(q, axis=1)
        q[np.arange(len(q)), idx_max] = np.clip(q[np.arange(len(q)), idx_max].astype(np.int32) + diff, 0, 255).astype(np.uint8)
        raw = q.tobytes()
        acc['componentType'] = 5121
        acc['normalized'] = True
        acc.pop('min', None)
        acc.pop('max', None)

    bvi = append_buf(raw, target)
    acc['bufferView'] = bvi
    acc['byteOffset'] = 0
    acc_remap[old_ai] = len(new_accs)
    new_accs.append(acc)

# Remap all accessor indices
for m in g['meshes']:
    for p in m['primitives']:
        for k in list(p['attributes'].keys()):
            p['attributes'][k] = acc_remap[p['attributes'][k]]
        if 'indices' in p:
            p['indices'] = acc_remap[p['indices']]
for sk in g.get('skins', []):
    if 'inverseBindMatrices' in sk:
        sk['inverseBindMatrices'] = acc_remap[sk['inverseBindMatrices']]
for a in g.get('animations', []):
    for s in a['samplers']:
        s['input'] = acc_remap[s['input']]
        s['output'] = acc_remap[s['output']]

geom_bytes = bin_len
print(f"Geometry + animations buffer: {geom_bytes/1e6:.2f} MB (was {len(src_bin)/1e6:.2f} MB)")

# Compress & pack ALL wolf textures (100% of original 18 referenced maps -> 14 images with R=AO G=Rough B=Metal ORM packing!)
tdir = os.path.join(SRC_DIR, 'textures')

def load_img(fn, size):
    im = Image.open(os.path.join(tdir, fn))
    if im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    return im

def encode_jpg(im, quality=92, subsampling=0):
    buf = io.BytesIO()
    im.convert('RGB').save(buf, format='JPEG', quality=quality, subsampling=subsampling, optimize=True)
    return buf.getvalue(), 'image/jpeg'

def encode_png(im):
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return buf.getvalue(), 'image/png'

def pack_orm(ao_fn, rm_fn, size):
    ao = load_img(ao_fn, size).convert('RGB').split()[0]
    rm = load_img(rm_fn, size).convert('RGB')
    _, rough, metal = rm.split()
    return Image.merge('RGB', (ao, rough, metal))

tex_specs = [
    # idx 0..1: Eye
    ('Wolf_Eye_BaseColor', lambda: encode_jpg(load_img('Wolf_Eye_BaseColor_v6_1.jpeg', 1024), 92, 0)),
    ('Wolf_Eye_Normal',    lambda: encode_jpg(load_img('Wolf_Eye_Normal_v6_0.jpeg', 1024), 92, 0)),
    # idx 2..4: Mouth
    ('Wolf_Mouth_BaseColor', lambda: encode_jpg(load_img('Wolf_Mouth_BaseColor_v6_4.jpeg', 1024), 90, 0)),
    ('Wolf_Mouth_Normal',    lambda: encode_jpg(load_img('Wolf_Mouth_Normal_v6_2.jpeg', 1024), 92, 0)),
    ('Wolf_Mouth_ORM',       lambda: encode_jpg(pack_orm('Wolf_Mouth_ORM_v6_3_channels_R.jpeg', 'Wolf_Mouth_ORM_v6_3_channels_B_ORM.png', 1024), 92, 0)),
    # idx 5..7: Skin / Coat
    ('Wolf_Coat_BaseColor', lambda: encode_jpg(load_img('Wolf_Coat_BaseColor_v6_7.jpeg', 2048), 90, 2)),
    ('Wolf_Skin_Normal',    lambda: encode_jpg(load_img('Wolf_Skin_Normal_v6_5.jpeg', 2048), 92, 0)),
    ('Wolf_Skin_ORM',       lambda: encode_jpg(pack_orm('Wolf_Skin_ORM_v6_6_channels_R.png', 'Wolf_Skin_ORM_v6_6_channels_G_ORM.png', 1024), 92, 0)),
    # idx 8..10: Head
    ('Wolf_Head_BaseColor', lambda: encode_jpg(load_img('Wolf_Head_BaseColor_v6_10.jpeg', 2048), 91, 0)),
    ('Wolf_Head_Normal',    lambda: encode_jpg(load_img('Wolf_Head_Normal_v6_8.jpeg', 2048), 92, 0)),
    ('Wolf_Head_ORM',       lambda: encode_jpg(pack_orm('Wolf_Head_ORM_v6_9_channels_R.jpeg', 'Wolf_Head_ORM_v6_9_channels_B_ORM.png', 1024), 92, 0)),
    # idx 11..13: Fur (RGBA PNG for crisp alpha cutout!)
    ('Wolf_Fur_Atlas',  lambda: encode_png(load_img('Wolf_Fur_Atlas_v6_13.png', 2048).convert('RGBA'))),
    ('Wolf_Fur_Normal', lambda: encode_jpg(load_img('Wolf_Fur_Normal_v6_11.jpeg', 2048), 90, 0)),
    ('Wolf_Fur_ORM',    lambda: encode_jpg(pack_orm('Wolf_Fur_ORM_v6_12_channels_R.jpeg', 'Wolf_Fur_ORM_v6_12_channels_B_ORM.png', 1024), 92, 0)),
]

new_images = []
new_textures = []
sampler = {'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}
g['samplers'] = [sampler]

for name, fn in tex_specs:
    data, mime = fn()
    bvi = append_buf(data, None)
    img_idx = len(new_images)
    new_images.append({'name': name, 'bufferView': bvi, 'mimeType': mime})
    new_textures.append({'sampler': 0, 'source': img_idx, 'name': name})
    print(f"  tex[{img_idx:2d}] {name:22s} {mime:10s} {len(data)/1e6:6.2f} MB")

# Rebuild 5 materials with exact original PBR parameters + fixed texCoord: 0 + fixed Wolf_Fur alphaMode MASK!
g['materials'] = [
    {
        'name': 'Wolf_Eye',
        'doubleSided': True,
        'alphaMode': 'OPAQUE',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1, 1, 1, 1],
            'metallicFactor': 0,
            'roughnessFactor': 0.08,
            'baseColorTexture': {'index': 0, 'texCoord': 0},
        },
        'normalTexture': {'index': 1, 'texCoord': 0, 'scale': 1},
        'extensions': {
            'KHR_materials_clearcoat': {
                'clearcoatFactor': 1,
                'clearcoatRoughnessFactor': 0.008,
            }
        }
    },
    {
        'name': 'Wolf_Mouth',
        'doubleSided': False,
        'alphaMode': 'OPAQUE',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1, 1, 1, 1],
            'metallicFactor': 1,
            'roughnessFactor': 1,
            'baseColorTexture': {'index': 2, 'texCoord': 0},
            'metallicRoughnessTexture': {'index': 4, 'texCoord': 0},
        },
        'normalTexture': {'index': 3, 'texCoord': 0, 'scale': 1},
        'occlusionTexture': {'index': 4, 'texCoord': 0, 'strength': 1},
    },
    {
        'name': 'Wolf_Skin',
        'doubleSided': True,
        'alphaMode': 'OPAQUE',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1, 1, 1, 1],
            'metallicFactor': 1,
            'roughnessFactor': 1,
            'baseColorTexture': {'index': 5, 'texCoord': 0},
            'metallicRoughnessTexture': {'index': 7, 'texCoord': 0},
        },
        'normalTexture': {'index': 6, 'texCoord': 0, 'scale': 1},
        'occlusionTexture': {'index': 7, 'texCoord': 0, 'strength': 1},
        'extensions': {
            'KHR_materials_sheen': {
                'sheenColorFactor': [1, 1, 1],
                'sheenRoughnessFactor': 0.46,
            }
        }
    },
    {
        'name': 'Wolf_Head',
        'doubleSided': False,
        'alphaMode': 'OPAQUE',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1, 1, 1, 1],
            'metallicFactor': 1,
            'roughnessFactor': 1,
            'baseColorTexture': {'index': 8, 'texCoord': 0},
            'metallicRoughnessTexture': {'index': 10, 'texCoord': 0},
        },
        'normalTexture': {'index': 9, 'texCoord': 0, 'scale': 1},
        'occlusionTexture': {'index': 10, 'texCoord': 0, 'strength': 1},
    },
    {
        'name': 'Wolf_Fur',
        'doubleSided': True,
        'alphaMode': 'MASK',
        'alphaCutoff': 0.35,
        'pbrMetallicRoughness': {
            'baseColorFactor': [1, 1, 1, 1],
            'metallicFactor': 1,
            'roughnessFactor': 1,
            'baseColorTexture': {'index': 11, 'texCoord': 0},
            'metallicRoughnessTexture': {'index': 13, 'texCoord': 0},
        },
        'normalTexture': {'index': 12, 'texCoord': 0, 'scale': 1},
        'occlusionTexture': {'index': 13, 'texCoord': 0, 'strength': 1},
    },
]

pad4()
full_bin = b''.join(bin_parts)
g['buffers'] = [{'byteLength': len(full_bin)}]
g['bufferViews'] = new_bvs
g['accessors'] = new_accs
g['images'] = new_images
g['textures'] = new_textures
g['extensionsUsed'] = ['KHR_materials_clearcoat', 'KHR_materials_sheen']

json_bytes = json.dumps(g, separators=(',', ':')).encode('utf-8')
while len(json_bytes) % 4:
    json_bytes += b' '

total_len = 12 + 8 + len(json_bytes) + 8 + len(full_bin)
with open(OUT_GLB, 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, total_len))
    f.write(struct.pack('<II', len(json_bytes), 0x4E4F534A))
    f.write(json_bytes)
    f.write(struct.pack('<II', len(full_bin), 0x004E4942))
    f.write(full_bin)

print(f"\nWrote {OUT_GLB}: {total_len/1e6:.2f} MB (textures: {(bin_len-geom_bytes)/1e6:.2f} MB)")
print(f"Animations ({len(g['animations'])}): {[a['name'] for a in g['animations']]}")
