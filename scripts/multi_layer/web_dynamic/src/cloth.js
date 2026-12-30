// The two playback paths. No dependency besides three (MIT).
import * as THREE from 'three';

// --- Arch A: spring bones, solved live ---------------------------------------------------------------------------
// Same solver as rig.py: steps of at most 1 / step_hz, point mass per bone, lag clamped to a box in the parent joint's frame.
export class SpringBones {
  constructor(skeleton, spec) {                      // rest places come from the bind matrices, so a garment can be put on in any pose
    const at = n => { const i = skeleton.bones.findIndex(b => b.name === n); if (i < 0) throw new Error('joint missing: ' + n); return i; }, get = n => skeleton.bones[at(n)];
    this.hz = spec.step_hz; this.fresh = true;
    this.bones = spec.bones.map(b => {
      const rest = new THREE.Vector3(...b.rest), inv = n => rest.clone().applyMatrix4(skeleton.boneInverses[at(n)]);
      const V = () => new THREE.Vector3(), parent = get(b.parent);
      return { ...b, node: get(b.name), parentNode: parent, local: inv(b.parent), follow: Object.entries(b.follow).map(([n, w]) => ({ o: get(n), w, local: inv(n) })),
        lo: new THREE.Vector3(...b.box_min), hi: new THREE.Vector3(...b.box_max), x: V(), v: V(), a0: V(), a1: V(), h0: V(), h1: V(), R0: new THREE.Quaternion(), R1: new THREE.Quaternion() };
    });
    Object.assign(this, { t: new THREE.Vector3(), a: new THREE.Vector3(), va: new THREE.Vector3(), d: new THREE.Vector3(), l: new THREE.Vector3(), home: new THREE.Vector3(), R: new THREE.Quaternion(), Ri: new THREE.Quaternion() });
  }
  reset() { this.fresh = true; }
  update(dt) {                                       // joints of this frame are already posed and their world matrices are up to date
    const { t, a, va, d, l, home, R, Ri } = this;
    // Whole steps that fill dt exactly. Fixed steps with a remainder put the bone up to one step (17 mm at walking feet) off its anchor and made it jitter.
    const n = this.fresh || !(dt > 0) ? 0 : Math.max(1, Math.ceil(dt * this.hz - 1e-6)), h = n ? dt / n : 0;
    for (const b of this.bones) {
      b.a0.copy(b.a1); b.h0.copy(b.h1); b.R0.copy(b.R1);
      b.a1.set(0, 0, 0); for (const f of b.follow) b.a1.addScaledVector(t.copy(f.local).applyMatrix4(f.o.matrixWorld), f.w);
      b.h1.copy(b.local).applyMatrix4(b.parentNode.matrixWorld); b.R1.setFromRotationMatrix(b.parentNode.matrixWorld);
      if (this.fresh) { b.x.copy(b.a1); b.v.set(0, 0, 0); }
      else if (n) va.copy(b.a1).sub(b.a0).divideScalar(dt); else va.set(0, 0, 0);
      const w2 = b.omega ** 2, c = 2 * b.zeta * b.omega;
      for (let s = 1; s <= n; s++) {
        const u = s / n; a.lerpVectors(b.a0, b.a1, u); home.lerpVectors(b.h0, b.h1, u); R.slerpQuaternions(b.R0, b.R1, u); Ri.copy(R).invert();
        b.v.addScaledVector(t.copy(a).sub(b.x), h * w2).addScaledVector(t.copy(va).multiplyScalar(b.carry).sub(b.v), h * c);
        b.x.addScaledVector(b.v, h);
        d.copy(b.x).sub(home).applyQuaternion(Ri); t.copy(d).clamp(b.lo, b.hi);
        if (!t.equals(d)) {
          l.copy(b.v).sub(va).applyQuaternion(Ri);
          for (const k of ['x', 'y', 'z']) if (t[k] !== d[k] && l[k] * d[k] > 0) l[k] *= 0.2;
          b.x.copy(t).applyQuaternion(R).add(home); b.v.copy(l).applyQuaternion(R).add(va);
        }
      }
      b.node.position.copy(b.parentNode.worldToLocal(t.copy(b.x))); b.node.quaternion.identity(); b.node.updateMatrixWorld(true);
    }
    this.fresh = false;
  }
}

// --- Arch B: int16 vertex cache, one per garment ------------------------------------------------------------------------------------
export class VertexCache {
  constructor(root, man, i16, tri) {
    Object.assign(this, { man, i16, tri, n: man.points, x: new Float32Array(man.points * 3), nrm: new Float32Array(man.points * 3) });
    this.scale = man.min.map((m, k) => (man.max[k] - m) / 65535); this.meshes = [];
    root.traverse(o => {
      if (!o.isMesh) return;
      const g = o.geometry, ref = g.attributes._ml; if (!ref) throw new Error('_ML attribute missing');
      const count = ref.count, r = new Uint32Array(count * 3);
      for (let i = 0; i < count; i++) { r[3 * i] = ref.getX(i); r[3 * i + 1] = ref.getY(i); r[3 * i + 2] = ref.getZ(i); }
      for (const k of ['position', 'normal']) g.setAttribute(k, new THREE.BufferAttribute(new Float32Array(count * 3), 3).setUsage(THREE.DynamicDrawUsage));
      g.deleteAttribute('_ml'); o.frustumCulled = false; this.meshes.push({ g, r, count });
    });
  }
  apply(f) {                                         // f: frame time in [0, frames); positions are blended between two cached frames
    const { i16, n, x, nrm, tri, scale, man } = this, F = i16.length / (3 * n), k = Math.floor(f) % F, u = f - Math.floor(f), A = k * n * 3, B = ((k + 1) % F) * n * 3;
    for (let i = 0, m = n * 3; i < m; i++) { const c = i % 3, p = i16[A + i]; x[i] = (p + (i16[B + i] - p) * u + 32768) * scale[c] + man.min[c]; }
    nrm.fill(0);
    for (let q = 0; q < tri.length; q += 3) {
      const a = tri[q] * 3, b = tri[q + 1] * 3, c = tri[q + 2] * 3;
      const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2], vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      nrm[a] += nx; nrm[a + 1] += ny; nrm[a + 2] += nz; nrm[b] += nx; nrm[b + 1] += ny; nrm[b + 2] += nz; nrm[c] += nx; nrm[c + 1] += ny; nrm[c + 2] += nz;
    }
    for (let i = 0; i < nrm.length; i += 3) { const l = 1 / (Math.sqrt(nrm[i] ** 2 + nrm[i + 1] ** 2 + nrm[i + 2] ** 2) || 1); nrm[i] *= l; nrm[i + 1] *= l; nrm[i + 2] *= l; }
    const h = man.thickness_m;
    for (const { g, r, count } of this.meshes) {
      const P = g.attributes.position.array, N = g.attributes.normal.array;
      for (let i = 0, j = 0; i < count; i++, j += 3) {
        const v = r[j] * 3, kind = r[j + 1], out = kind === 0 || kind === 2 ? h : 0;
        P[j] = x[v] + out * nrm[v]; P[j + 1] = x[v + 1] + out * nrm[v + 1]; P[j + 2] = x[v + 2] + out * nrm[v + 2];
        if (kind === 0 || kind === 4) { N[j] = nrm[v]; N[j + 1] = nrm[v + 1]; N[j + 2] = nrm[v + 2]; }
        else if (kind === 1) { N[j] = -nrm[v]; N[j + 1] = -nrm[v + 1]; N[j + 2] = -nrm[v + 2]; }
        else { const e = r[j + 2] * 3, a = x[v] - x[e], b = x[v + 1] - x[e + 1], c = x[v + 2] - x[e + 2], l = 1 / (Math.hypot(a, b, c) || 1); N[j] = a * l; N[j + 1] = b * l; N[j + 2] = c * l; }
      }
      g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = true;
    }
  }
}
