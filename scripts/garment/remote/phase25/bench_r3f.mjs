// Main-thread cost per frame of the exported GLBs in three.js, measured with Node (no GPU, no browser).
//   node bench_r3f.mjs <three folder> <garment ids...>      prints one JSON object
// Method 1: AnimationMixer (body joints) + live spring solver with capsule collision + matrix update + skeleton palette.
// Method 2: AnimationMixer on morph weights; and, as alternative, linear interpolation of a float32 vertex cache on the CPU.
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url';
const [root, ...ids] = process.argv.slice(2);
const THREE = await import(pathToFileURL(path.resolve(root, 'build/three.module.js')));
const { GLTFLoader } = await import(pathToFileURL(path.resolve(root, 'examples/jsm/loaders/GLTFLoader.js')));
globalThis.self = globalThis; globalThis.ProgressEvent ??= class {};

function strip(file) {            // textures need a browser: drop the material side, keep geometry, skin and clip
  const b = fs.readFileSync(file), n = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + n));
  for (const k of ['materials', 'textures', 'images', 'samplers', 'extensionsUsed']) delete j[k];
  for (const m of j.meshes) for (const p of m.primitives) delete p.material;
  let t = Buffer.from(JSON.stringify(j)); t = Buffer.concat([t, Buffer.alloc((4 - t.length % 4) % 4, 32)]);
  const h = Buffer.alloc(20), body = b.subarray(20 + n);
  h.writeUInt32LE(0x46546C67, 0); h.writeUInt32LE(2, 4); h.writeUInt32LE(20 + t.length + body.length, 8); h.writeUInt32LE(t.length, 12); h.writeUInt32LE(0x4E4F534A, 16);
  const o = Buffer.concat([h, t, body]); return o.buffer.slice(o.byteOffset, o.byteOffset + o.byteLength);
}
const load = f => new Promise((ok, no) => new GLTFLoader().parse(strip(f), '', ok, no));
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return +s[Math.floor((s.length - 1) * p)].toFixed(4); };
function time(fn, n = 3000, warm = 600) {
  const t = []; for (let i = 0; i < n + warm; i++) { const s = performance.now(); fn(i); if (i >= warm) t.push(performance.now() - s); }
  return { p50: pct(t, .5), p95: pct(t, .95) };
}
class Springs {
  constructor(scene, meta) {
    const get = n => scene.getObjectByName(n); this.sub = meta.substeps_per_frame;
    this.caps = meta.runtime_colliders_capsules.map(c => ({ a: get(c.bone), b: get(c.end), r: c.radius_m, A: new THREE.Vector3(), B: new THREE.Vector3() }));
    this.free = [];
    for (const s of meta.spring_bones) {
      const many = s.joints_m.length > 2;
      for (let q = 0; q < s.joints_m.length - 1; q++) {
        const bone = get(many ? `${s.name}_${q}` : s.name), end = bone.children.find(c => c.name.startsWith(s.name));
        this.free.push({ s, bone, tip: end.position.clone(), follow: Object.entries(s.follows).map(([n, w]) => ({ o: get(n), w, local: new THREE.Vector3() })), x: null, u: new THREE.Vector3(), tgt: new THREE.Vector3(), prev: new THREE.Vector3() });
      }
    }
    scene.updateMatrixWorld(true);
    for (const f of this.free) { f.rest = f.tip.clone().applyMatrix4(f.bone.matrixWorld); for (const q of f.follow) q.local.copy(f.rest).applyMatrix4(q.o.matrixWorld.clone().invert()); }
    this.v = new THREE.Vector3(); this.w = new THREE.Vector3(); this.q = new THREE.Quaternion(); this.seg = new THREE.Line3();
  }
  step(dt) {
    const { v, w } = this;
    for (const c of this.caps) { c.A.setFromMatrixPosition(c.a.matrixWorld); c.B.setFromMatrixPosition(c.b.matrixWorld); }
    for (const f of this.free) {
      f.tgt.set(0, 0, 0); for (const q of f.follow) f.tgt.addScaledVector(v.copy(q.local).applyMatrix4(q.o.matrixWorld), q.w);
      if (!f.x) { f.x = f.tgt.clone(); f.prev.copy(f.tgt); }
      const h = dt / this.sub, o = f.s.omega_rad_s, z = f.s.damping_ratio;
      for (let k = 0; k < this.sub; k++) {
        v.copy(f.tgt).sub(f.x).multiplyScalar(o * o).addScaledVector(f.u, -2 * z * o).addScaledVector(w.copy(f.tgt).sub(f.prev), .7 * z * o / dt);
        f.u.addScaledVector(v, h); f.x.addScaledVector(f.u, h);
        for (const c of this.caps) { this.seg.set(c.A, c.B).closestPointToPoint(f.x, true, w); const d = f.x.distanceTo(w); if (d < c.r && d > 1e-9) f.x.sub(w).multiplyScalar(c.r / d).add(w); }
      }
      f.prev.copy(f.tgt);
      v.copy(f.x); f.bone.parent.worldToLocal(v).sub(f.bone.position).normalize(); f.bone.quaternion.setFromUnitVectors(w.copy(f.tip).normalize(), v); f.bone.updateMatrixWorld(true);
    }
  }
}
const out = { node: process.version, three: THREE.REVISION, frames_timed: 3000, garments: {} };
for (const id of ids) {
  const d = 'outputs/phase25', meta = JSON.parse(fs.readFileSync(`${d}/rwt_glbs/track_${id}_springbones.json`));
  const a = await load(`${d}/rwt_glbs/track_${id}_rwt.glb`), dt = 1 / 60; let skin; a.scene.traverse(o => { if (o.isSkinnedMesh) skin = o; });
  const names = new Set(meta.spring_bones.map(s => s.name)), clip = a.animations[0], mix = new THREE.AnimationMixer(a.scene);
  const sp = new Springs(a.scene, meta);
  const body = new THREE.AnimationClip('body', clip.duration, clip.tracks.filter(t => ![...names].some(n => t.name.startsWith(n))));
  const act = mix.clipAction(body); act.play();
  const baked = () => { mix.update(dt); a.scene.updateMatrixWorld(true); skin.skeleton.update(); };
  const m1 = time(baked), live = time(() => { mix.update(dt); a.scene.updateMatrixWorld(true); sp.step(dt); skin.skeleton.update(); });
  const finite = sp.free.every(f => Number.isFinite(f.x.x + f.x.y + f.x.z));
  const b = await load(`${d}/warp_glbs/track_${id}_warp_preview.glb`), mw = new THREE.AnimationMixer(b.scene); mw.clipAction(b.animations[0]).play(); let mm; b.scene.traverse(o => { if (o.isMesh) mm = o; });
  const morph = time(() => { mw.update(dt); b.scene.updateMatrixWorld(true); });
  const p = mm.geometry.attributes.position.array, P = [p, ...mm.geometry.morphAttributes.position.map(x => x.array)], N = [p, ...mm.geometry.morphAttributes.normal.map(x => x.array)], o1 = new Float32Array(p.length), o2 = new Float32Array(p.length);
  const lerp = time(i => { const f = (i * .4) % 23, k = Math.floor(f), t = f - k; for (const [A, o] of [[P, o1], [N, o2]]) { const x = A[k], y = A[k + 1]; for (let q = 0; q < o.length; q++) o[q] = x[q] + (y[q] - x[q]) * t; } }, 1500, 300);
  out.garments[id] = { rwt_mixer_and_skeleton_ms: m1, rwt_with_live_springs_ms: live, springs_finite: finite, spring_segments: sp.free.length, skin_bones: skin.skeleton.bones.length, vertices: p.length / 3, warp_morph_mixer_ms: morph, warp_morph_targets: mm.morphTargetInfluences.length, warp_cache_lerp_ms: lerp, warp_cache_upload_bytes_per_frame: p.byteLength * 2 };
}
console.log(JSON.stringify(out, null, 1));
