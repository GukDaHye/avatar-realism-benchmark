// Garment slots on one body skeleton: taken from web_dynamic/src/viewer_dynamic.jsx (Phase 3, Arch A live), without the test modes and the vertex cache.
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { SpringBones } from './cloth.js';

export const loader = new GLTFLoader().setDRACOLoader(new DRACOLoader().setDecoderPath('./vendor/draco/'));
const SLOT = { top: 'top', top_untucked: 'top', bottom: 'bottom', jacket: 'jacket' };

function inFileOrder(g) {                              // same triangle numbering as ml_common.glb_triangles
  const parts = [];
  g.scene.traverse(o => { if (o.isMesh) { const a = g.parser.associations.get(o); parts.push([a.meshes, a.primitives ?? 0, o]); } });
  return parts.sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(p => p[2]);
}

export async function loadGarment(name, rules) {
  const g = await loader.loadAsync('./' + rules.layers[name].file);
  let first = 0;
  const meshes = inFileOrder(g).map(o => {
    const full = o.geometry.index, e = { o, full, first, n: full.count / 3 };
    first += e.n; o.castShadow = o.receiveShadow = true; o.frustumCulled = false;
    for (const k of ['map', 'normalMap']) if (o.material[k]) o.material[k].anisotropy = 8;
    return e;
  });
  const L = { name, slot: SLOT[name], root: g.scene, meshes, triangles: first, cache: new Map(), rule: rules.layers[name], hidden: 0 };
  if (L.rule) {                                        // a mask made for another file must fail, not hide wrong cloth
    if (L.rule.web_triangle_count !== first) throw new Error(`${name}: mask is for ${L.rule.web_triangle_count} triangles, file has ${first}`);
    const c = new THREE.Vector3(), p = new THREE.Vector3();
    for (const [i, want] of L.rule.web_probes) {
      const e = meshes.find(e => i >= e.first && i < e.first + e.n); c.set(0, 0, 0);
      for (let k = 0; k < 3; k++) c.add(p.fromBufferAttribute(e.o.geometry.attributes.position, e.full.getX((i - e.first) * 3 + k)));
      if (c.divideScalar(3).distanceTo(p.set(...want)) > 1e-3) throw new Error(`${name}: occlusion mask does not match this file (triangle ${i})`);
    }
    L.probes = L.rule.web_probes.length;
  }
  {
    g.scene.traverse(o => { L.spec ??= o.userData?.springBones; });
    for (const e of meshes) {                          // second rest shape of the blazer, for the untucked tee
      const a = e.o.geometry.attributes, f = a._fit; if (!f) continue;
      const p = new Float32Array(f.count * 3);
      for (let i = 0; i < f.count; i++) { p[3 * i] = a.position.getX(i) + f.getX(i); p[3 * i + 1] = a.position.getY(i) + f.getY(i); p[3 * i + 2] = a.position.getZ(i) + f.getZ(i); }
      e.shape = [a.position, new THREE.BufferAttribute(p, 3)]; e.o.geometry.deleteAttribute('_fit');
    }
  }
  return L;
}

export class Outfit {
  constructor(body, rules) {
    Object.assign(this, { group: new THREE.Group(), body, rules, worn: {}, store: {}, t: 0 });
    this.joints = {}; this.skins = [];
    body.scene.traverse(o => { if (o.isBone) this.joints[o.name] = o; if (o.isMesh) { this.skins.push(o); o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } });
    this.mixer = new THREE.AnimationMixer(body.scene); this.mixer.clipAction(body.animations[0]).play();
    this.group.add(body.scene);
  }
  bind(L) {                                            // garment meshes follow the joints of the body; its own copy of the joints is dropped
    const old = L.meshes[0].o.skeleton, names = new Set(L.spec.bones.map(b => b.name)); L.springNodes = [];
    const bones = old.bones.map(b => {
      if (!names.has(b.name)) { if (!this.joints[b.name]) throw new Error('body has no joint ' + b.name); return this.joints[b.name]; }
      const n = new THREE.Bone(); n.name = b.name; this.joints[L.spec.bones.find(s => s.name === b.name).parent].add(n); L.springNodes.push(n); return n;
    });
    const sk = new THREE.Skeleton(bones, old.boneInverses.map(m => m.clone()));
    for (const { o } of L.meshes) { o.bind(sk, o.bindMatrix); }
    L.meshes.forEach(({ o }) => { o.removeFromParent(); L.root.add(o); });
    for (const c of [...L.root.children]) if (!c.isMesh) L.root.remove(c);
    old.dispose(); L.skeleton = sk; L.springs = new SpringBones(sk, L.spec);
  }
  put(L) {                                             // puts a loaded garment into its slot
    const old = this.worn[L.slot];
    if (old === L) return;
    if (old) this.group.remove(old.root);
    this.store[L.name] = L; this.worn[L.slot] = L; L.root.visible = true; L.springs?.reset(); this.group.add(L.root); this.refresh();
  }
  show(slot, on) { const L = this.worn[slot]; L.root.visible = on; if (on) L.springs?.reset(); this.refresh(); }
  refresh() {                               // which triangles are drawn, and which shape the blazer has, for what is worn NOW
    const L = Object.values(this.worn), on = L.filter(l => l.root.visible).map(l => l.name), fit = on.includes('top_untucked') ? 1 : 0;
    for (const l of L) {
      const by = l.rule ? Object.keys(l.rule.hidden_by).filter(k => on.includes(k)).sort() : [], key = by.join('+');
      if (!l.cache.has(key)) {
        const hide = new Uint8Array(l.triangles);
        for (const k of by) for (const [a, n] of l.rule.hidden_by[k].web_triangle_ranges) hide.fill(1, a, a + n);
        l.cache.set(key, { hidden: hide.reduce((x, y) => x + y, 0), index: l.meshes.map(m => {
          if (!by.length) return m.full;
          const src = m.full.array, out = new src.constructor(m.full.count); let j = 0;
          for (let i = 0; i < m.n; i++) if (!hide[m.first + i]) { out[j++] = src[3 * i]; out[j++] = src[3 * i + 1]; out[j++] = src[3 * i + 2]; }
          return new THREE.BufferAttribute(out.slice(0, j), 1);
        }) });
      }
      const c = l.cache.get(key); l.hidden = c.hidden;
      l.meshes.forEach((m, i) => { m.o.geometry.setIndex(c.index[i]); if (m.shape) m.o.geometry.setAttribute('position', m.shape[fit]); });
    }
  }
  drawn() { return Object.fromEntries(Object.values(this.worn).map(l => [l.name, l.root.visible ? l.meshes.reduce((n, m) => n + m.o.geometry.index.count / 3, 0) : 0])); }
  pose(t, dt) {                                        // t in seconds, one clock for body and all layers
    this.mixer.setTime(t % 1);
    this.body.scene.updateMatrixWorld(true);
    for (const L of Object.values(this.worn)) {
      if (!L.root.visible) continue;
      L.springs?.update(dt);
    }
  }
  seek(t) { this.t = t; for (const L of Object.values(this.worn)) L.springs?.reset(); this.pose(t, 0); }
  step(dt) { this.t += dt; this.pose(this.t, dt); }
}
