// glb_tools.mjs center in.glb out.glb   moves the vertex positions so that the box centre is 0; nothing else changes. Draco again, on a finer grid than the source.
// glb_tools.mjs facts a.glb ...         what is in the finished files, read after decoding
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRDracoMeshCompression } from '@gltf-transform/extensions';
import draco3d from 'draco3dgltf';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'draco3d.decoder': await draco3d.createDecoderModule(), 'draco3d.encoder': await draco3d.createEncoderModule() });
const [mode, ...files] = process.argv.slice(2), sha = b => createHash('sha256').update(b).digest('hex'), mm = v => Math.round(v * 1e7) / 1e4;
const prims = d => d.getRoot().listMeshes().flatMap(m => m.listPrimitives());
function box(d) {
  const lo = [1 / 0, 1 / 0, 1 / 0], hi = [-1 / 0, -1 / 0, -1 / 0], v = [];
  for (const p of prims(d)) for (const i of p.getIndices().getArray()) { p.getAttribute('POSITION').getElement(i, v); for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], v[k]); hi[k] = Math.max(hi[k], v[k]); } }
  return { lo, hi, c: lo.map((x, k) => (x + hi[k]) / 2) };
}
function flat(d) {
  for (const n of d.getRoot().listNodes()) if (n.getMatrix().some((x, i) => x !== (i % 5 ? 0 : 1))) throw new Error('node transform: ' + n.getName());
}
// Every triangle as position + normal + both UVs of its corners, starting at its smallest corner; nearest match through a grid on the centroid.
function triangles(d, shift) {
  const out = [], v = [];
  for (const p of prims(d)) {
    const at = ['POSITION', 'NORMAL', 'TEXCOORD_0', 'TEXCOORD_1'].map(k => p.getAttribute(k)).filter(Boolean), ix = p.getIndices().getArray();
    for (let t = 0; t < ix.length; t += 3) out.push([0, 1, 2].map(c => at.map((a, k) => { a.getElement(ix[t + c], v); return v.slice(0, a.getElementSize()).map((x, i) => k ? x : x + shift[i]); })));
  }
  return out;
}
function compare(a, b, shift) {                        // worst difference between each triangle of b (moved back) and its best partner in a
  const A = triangles(a, [0, 0, 0]), B = triangles(b, shift.map(x => -x)), S = 5e-4, grid = new Map();
  const mid = t => [0, 1, 2].map(k => (t[0][0][k] + t[1][0][k] + t[2][0][k]) / 3), key = c => c.join();
  A.forEach((t, i) => { const c = key(mid(t).map(x => Math.floor(x / S))); grid.has(c) ? grid.get(c).push(i) : grid.set(c, [i]); });
  const diff = (s, t, r, k) => Math.max(...[0, 1, 2].map(c => Math.hypot(...s[c][k].map((x, i) => x - t[(c + r) % 3][k][i])))), used = new Set(), worst = { position: 0, normal: 0, uv0: 0, uv1: 0 };
  let missing = 0;
  for (const t of B) {
    const c = mid(t).map(x => Math.floor(x / S)); let best = null;
    for (let x = -1; x < 2; x++) for (let y = -1; y < 2; y++) for (let z = -1; z < 2; z++) for (const i of grid.get(key([c[0] + x, c[1] + y, c[2] + z])) ?? []) for (let r = 0; r < 3; r++) {
      const e = [0, 1, 2, 3].map(k => t[0][k] ? diff(t, A[i], r, k) : 0), s = e[0] + e[2]; if (!best || s < best.s) best = { s, e, i };
    }
    if (!best) { missing++; continue; }
    used.add(best.i); worst.position = Math.max(worst.position, best.e[0]); worst.normal = Math.max(worst.normal, best.e[1]); worst.uv0 = Math.max(worst.uv0, best.e[2]); worst.uv1 = Math.max(worst.uv1, best.e[3]);
  }
  return { triangles: [A.length, B.length], without_partner: missing, source_triangles_used: used.size, worst_position_mm: worst.position * 1000, worst_normal_deg: worst.normal * 180 / Math.PI, worst_print_uv_texels_at_3584: worst.uv0 * 3584, worst_weave_uv_texels_at_512: worst.uv1 * 512 };
}
const materials = d => JSON.stringify(d.getRoot().listMaterials().map(m => [m.getName(), m.getDoubleSided(), m.getBaseColorFactor(), m.getMetallicFactor(), m.getRoughnessFactor(), m.getNormalScale(), m.getOcclusionStrength(), m.getAlphaMode(), ...m.listExtensions().map(e => [e.extensionName, e.getSheenColorFactor?.(), e.getSheenRoughnessFactor?.(), e.getSpecularFactor?.()])]));
if (mode === 'center') {
  const [src, dst] = files, d = await io.read(src), v = []; flat(d);
  const before = box(d), done = new Set();
  for (const p of prims(d)) { const a = p.getAttribute('POSITION'); if (done.has(a)) continue; done.add(a); for (let i = 0; i < a.getCount(); i++) { a.getElement(i, v); a.setElement(i, v.map((x, k) => x - before.c[k])); } }
  d.createExtension(KHRDracoMeshCompression).setRequired(true).setEncoderOptions({ method: KHRDracoMeshCompression.EncoderMethod.EDGEBREAKER, encodeSpeed: 1, decodeSpeed: 5, quantizationBits: { POSITION: 16, NORMAL: 14, TEX_COORD: 16, COLOR: 8, GENERIC: 12 } });
  await io.write(dst, d);
  const s = await io.read(src), o = await io.read(dst), shift = before.c.map(x => -x), tex = x => x.getRoot().listTextures().map(t => [t.getName(), sha(t.getImage())]);
  const wrong = compare(s, o, [shift[0] + 0.0002, shift[1], shift[2]]);   // known answer: 0.2 mm off must show up
  console.log(JSON.stringify({ source_center_m: before.c, translation_m: shift, center_after_mm: box(o).c.map(mm), textures_byte_identical: JSON.stringify(tex(s)) === JSON.stringify(tex(o)), materials_identical: materials(s) === materials(o), compared_with_source: compare(s, o, shift), control_with_0_2_mm_error: { worst_position_mm: wrong.worst_position_mm, without_partner: wrong.without_partner } }));
} else {
  const out = {};
  for (const f of files) {
    const raw = fs.readFileSync(f), j = JSON.parse(raw.subarray(20, 20 + raw.readUInt32LE(12))), d = await io.read(f), b = box(d), P = j.meshes.flatMap(m => m.primitives); let bad = 0;
    flat(d);
    for (const a of d.getRoot().listAccessors()) for (const x of a.getArray()) if (!Number.isFinite(x)) bad++;
    const t = prims(d).reduce((n, p) => n + p.getIndices().getCount() / 3, 0);
    out[f.split('/').pop()] = { size_bytes: raw.length, size_mb: +(raw.length / 1e6).toFixed(3), sha256: sha(raw), draco_required: (j.extensionsRequired ?? []).includes('KHR_draco_mesh_compression'), draco_primitives: `${P.filter(p => p.extensions?.KHR_draco_mesh_compression).length}/${P.length}`, triangles: t,
      bbox_center_mm: b.c.map(mm), bbox_center_offset_mm: +(Math.hypot(...b.c) * 1000).toFixed(4), bbox_size_m: b.hi.map((x, k) => +(x - b.lo[k]).toFixed(4)), nan_or_inf_values: bad, double_sided_all: d.getRoot().listMaterials().every(m => m.getDoubleSided()), all_images_embedded: (j.images ?? []).every(i => 'bufferView' in i),
      images: d.getRoot().listTextures().map(x => ({ name: x.getName(), px: x.getSize(), mime: x.getMimeType() })) };
  }
  console.log(JSON.stringify(out));
}
