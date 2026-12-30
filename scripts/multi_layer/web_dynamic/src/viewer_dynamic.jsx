// React Three Fiber player of the moving three-layer outfit. Look (light, tone mapping, camera) = web_verify/src/viewer.jsx.
// ?method=arch_a_live    separate skinned GLBs on ONE body skeleton, spring bones solved in JS every frame, runtime occlusion masks, slots can be changed while it plays
// ?method=arch_a_baked   same GLBs, spring tracks of the clip instead of the solver
// ?method=arch_b_cache   base GLBs + three int16 vertex caches of the server simulation, one clock, normals computed in JS every frame
import { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { SpringBones, VertexCache } from './cloth.js';

const q = new URLSearchParams(location.search), METHOD = q.get('method') || 'arch_a_live', CAPTURE = q.get('capture') === '1';
const ARCH = METHOD.startsWith('arch_b') ? 'b' : 'a', LIVE = METHOD === 'arch_a_live';
const json = async u => (await fetch(u)).json(), bin = async u => (await fetch(u)).arrayBuffer();
const cfg = await json('config.json');
const post = (path, body) => fetch(path, { method: 'POST', body });
const fail = e => { console.error(e); post('error', String(e?.stack || e)); };
window.addEventListener('error', e => fail(e.error || e.message));
window.addEventListener('unhandledrejection', e => fail(e.reason));
const loader = new GLTFLoader().setDRACOLoader(new DRACOLoader().setDecoderPath('draco/'));
const FPS = 24, FRAMES = 24, SLOT = { top: 'top', top_untucked: 'top', bottom: 'bottom', jacket: 'jacket' };

function inFileOrder(g) {                              // same triangle numbering as ml_common.glb_triangles
  const parts = [];
  g.scene.traverse(o => { if (o.isMesh) { const a = g.parser.associations.get(o); parts.push([a.meshes, a.primitives ?? 0, o]); } });
  return parts.sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(p => p[2]);
}

async function loadGarment(name, rules, manifest) {
  const m = manifest?.layers[name];
  const [g, i16, tri] = await Promise.all([loader.loadAsync(`glb/arch_${ARCH}_${name}.glb`), m && bin('cache/' + m.cache), m && bin('cache/' + m.topology)]);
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
  if (m) L.vertexCache = new VertexCache(g.scene, { ...m, frames: manifest.frames }, new Int16Array(i16), new Uint16Array(tri));
  else {
    L.clip = g.animations[0];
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

class Outfit {
  constructor(body, rules, manifest) {
    Object.assign(this, { group: new THREE.Group(), body, rules, manifest, worn: {}, store: {}, mixers: new Map(), t: 0, masking: true });
    this.joints = {}; this.skins = [];
    body.scene.traverse(o => { if (o.isBone) this.joints[o.name] = o; if (o.isMesh) { this.skins.push(o); o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } });
    this.mixer = new THREE.AnimationMixer(body.scene); this.mixer.clipAction(body.animations[0]).play();
    this.group.add(body.scene);
  }
  bind(L) {                                            // garment meshes follow the joints of the body; its own copy of the joints is dropped
    if (L.vertexCache) return;
    if (!LIVE) { const m = new THREE.AnimationMixer(L.root); m.clipAction(L.clip).play(); this.mixers.set(L, m); return; }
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
  drop(L) {
    if (this.worn[L.slot] === L) { this.group.remove(L.root); delete this.worn[L.slot]; }
    delete this.store[L.name]; this.mixers.delete(L); L.springNodes?.forEach(n => n.removeFromParent()); L.skeleton?.dispose();
    for (const { o } of L.meshes) { o.geometry.dispose(); for (const v of Object.values(o.material)) if (v?.isTexture) { v.image?.close?.(); v.dispose(); } o.material.dispose(); }
  }
  show(slot, on) { const L = this.worn[slot]; L.root.visible = on; if (on) L.springs?.reset(); this.refresh(); }
  refresh(rebuild = false) {                           // which triangles are drawn, and which shape the blazer has, for what is worn NOW
    const L = Object.values(this.worn), on = L.filter(l => l.root.visible).map(l => l.name), fit = on.includes('top_untucked') ? 1 : 0;
    for (const l of L) {
      const by = this.masking && l.rule ? Object.keys(l.rule.hidden_by).filter(k => on.includes(k)).sort() : [], key = by.join('+');
      if (rebuild) l.cache.clear();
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
      this.mixers.get(L)?.setTime(t % 1);
      L.vertexCache?.apply((t % 1) * FPS); L.springs?.update(dt);
    }
  }
  seek(t) { this.t = t; for (const L of Object.values(this.worn)) L.springs?.reset(); this.pose(t, 0); }
  step(dt) { this.t += dt; this.pose(this.t, dt); }
}

function useAssets() {
  const [a, set] = useState(null);
  useEffect(() => { (async () => {
    const t0 = performance.now(), manifest = ARCH === 'b' ? await json('cache/manifest.json') : null, rules = await json(`glb/arch_${ARCH}_occlusion_masks.json`);
    const [body, ...ls] = await Promise.all([loader.loadAsync('glb/body.glb'), ...['top', 'bottom', 'jacket'].map(n => loadGarment(n, rules, manifest))]);
    const outfit = new Outfit(body, rules, manifest);
    for (const L of ls) { outfit.bind(L); outfit.put(L); }
    outfit.seek(0);
    set({ outfit, load_ms: performance.now() - t0 });
  })().catch(fail); }, []);
  return a;
}

function Studio() {
  const { gl, scene } = useThree();
  useEffect(() => {
    const p = new THREE.PMREMGenerator(gl), rt = p.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = rt.texture; scene.environmentIntensity = cfg.env_intensity; scene.background = new THREE.Color(cfg.background);
    return () => { rt.dispose(); p.dispose(); };
  }, [gl, scene]);
  const target = useMemo(() => { const o = new THREE.Object3D(); o.position.set(0, 1.1, 0); return o; }, []);
  const [az, el] = cfg.key_az_el_deg.map(THREE.MathUtils.degToRad), d = 3;
  return <><primitive object={target} />
    <directionalLight castShadow target={target} intensity={cfg.key_intensity} position={[d * Math.cos(el) * Math.sin(az), 1.1 + d * Math.sin(el), d * Math.cos(el) * Math.cos(az)]}
      shadow-mapSize={[2048, 2048]} shadow-radius={6} shadow-bias={-0.0004} shadow-normalBias={0.004} shadow-camera-left={-1.05} shadow-camera-right={1.05} shadow-camera-top={1.05} shadow-camera-bottom={-1.05} shadow-camera-near={1} shadow-camera-far={5} />
    <directionalLight target={target} intensity={cfg.back_intensity} position={[-1.7, 3, -2.2]} /></>;
}

function place(cam, v) {
  const a = THREE.MathUtils.degToRad(v.az), e = THREE.MathUtils.degToRad(v.el || 0), d = v.span / 2 / Math.tan(THREE.MathUtils.degToRad(cfg.fov) / 2);
  cam.position.set(v.target[0] + d * Math.cos(e) * Math.sin(a), v.target[1] + d * Math.sin(e), v.target[2] + d * Math.cos(e) * Math.cos(a));
  cam.fov = cfg.fov; cam.near = 0.02; cam.far = 20; cam.updateProjectionMatrix(); cam.lookAt(...v.target); cam.updateMatrixWorld();
}
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor((s.length - 1) * p)]; };
const stat = a => ({ median: pct(a, 0.5), max: Math.max(...a), first: a[0], n: a.length });

async function capture(state, { outfit, load_ms }) {
  const { gl, scene, camera, advance } = state, ctx = gl.getContext(), px = new Uint8Array(4);
  const frame = () => advance(performance.now()), finish = () => ctx.readPixels(0, 0, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, px);  // blocks until the GPU is done
  for (const o of outfit.skins) o.visible = cfg.body;
  place(camera, cfg.timing_view); await gl.compileAsync(scene, camera);
  for (let i = 0; i < 4; i++) { frame(); finish(); }
  // 1. Sustained playback: 1-second loops of 60 displayed frames, clip + solver / cache + render, one GPU sync per loop, no vsync.
  const DT = 1 / 60, loops = [], up = [];
  outfit.seek(0);
  for (let l = 0; l < cfg.loops + 2; l++) {
    const s = performance.now();
    for (let i = 0; i < 60; i++) { outfit.step(DT); frame(); }
    finish(); if (l > 1) loops.push((performance.now() - s) / 60);
  }
  for (let r = 0; r < 8; r++) { const s = performance.now(); for (let i = 0; i < 30; i++) outfit.step(DT); up.push((performance.now() - s) / 30); frame(); }   // the browser clock has 0.1 ms steps
  finish();
  const draw = { draw_calls: gl.info.render.calls, triangles_rendered_with_shadow_pass: gl.info.render.triangles };
  // 2. Paced by the display: what a page really gets.
  const gaps = await new Promise(ok => { const g = []; let last = 0; const tick = n => { if (last) { g.push(n - last); outfit.step(Math.min(n - last, 50) / 1000); } last = n; frame(); g.length < cfg.paced_frames ? requestAnimationFrame(tick) : ok(g); }; requestAnimationFrame(tick); });
  // 3. Latency of a click while the clip plays, until the GPU has finished the new picture (pose + masks + frame).
  const timed = async f => { outfit.step(DT); frame(); finish(); const s = performance.now(); await f(); outfit.step(DT); frame(); finish(); return performance.now() - s; };
  const plain = []; for (let i = 0; i < 12; i++) plain.push(await timed(() => {}));
  const toggle = {}, counts = { all_on: outfit.drawn() };
  for (const slot of ['jacket', 'top', 'bottom']) {
    const off = [], on = [], rebuilt = [];
    for (let i = 0; i < 8; i++) { off.push(await timed(() => outfit.show(slot, false))); if (!i) counts[slot + '_off'] = outfit.drawn(); on.push(await timed(() => outfit.show(slot, true))); }
    for (let i = 0; i < 8; i++) rebuilt.push(await timed(() => { outfit.worn[slot].root.visible = i % 2 === 1; outfit.worn[slot].springs?.reset(); outfit.refresh(true); }));
    toggle[slot] = { off_ms: stat(off), on_ms: stat(on), index_rebuilt_from_ranges_ms: stat(rebuilt) };
  }
  counts.all_on_again = outfit.drawn(); counts.full = Object.fromEntries(Object.values(outfit.worn).map(l => [l.name, l.triangles]));
  let swap = null;
  if (ARCH === 'a') {
    const tucked = outfit.worn.top, cold = [], back = [], warm = [];
    for (let i = 0; i < 3; i++) {                      // first use: local fetch, Draco and image decode, binding, texture upload, masks, first frame
      if (outfit.store.top_untucked) outfit.drop(outfit.store.top_untucked);
      cold.push(await timed(async () => { const L = await loadGarment('top_untucked', outfit.rules); outfit.bind(L); outfit.put(L); }));
      if (!i) { counts.untucked = outfit.drawn(); await timed(() => outfit.show('jacket', false)); counts.untucked_jacket_off = outfit.drawn(); await timed(() => outfit.show('jacket', true)); }
      back.push(await timed(() => outfit.put(tucked)));
    }
    const un = outfit.store.top_untucked;
    for (let i = 0; i < 12; i++) warm.push(await timed(() => outfit.put(i % 2 ? tucked : un)));
    swap = { tucked_to_untucked_first_load_ms: stat(cold), back_to_loaded_tucked_ms: stat(back), both_loaded_ms: stat(warm) };
  }
  // 4. Geometry exactly as displayed, for the penetration tests: all 24 frames, driven at 120 Hz.
  const v = new THREE.Vector3(), dumped = {}, springPos = {};
  const dump = async tag => {
    const all = Object.values(outfit.worn).flatMap(L => L.meshes.map(m => m.o)), total = all.reduce((n, o) => n + o.geometry.attributes.position.count, 0), D = new Float32Array(FRAMES * total * 3); let k = 0;
    dumped[tag] = Object.fromEntries(Object.values(outfit.worn).map(L => [L.name, L.meshes.reduce((n, m) => n + m.o.geometry.attributes.position.count, 0)]));
    outfit.seek(0);
    for (let f = 0; f < FRAMES; f++) {
      if (f) for (let i = 0; i < 5; i++) outfit.step(1 / 120);
      if (ARCH === 'b') for (const L of Object.values(outfit.worn)) L.vertexCache.apply(f);
      outfit.group.updateMatrixWorld(true);
      for (const o of all) for (let i = 0; i < o.geometry.attributes.position.count; i++) { o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld); D[k++] = v.x; D[k++] = v.y; D[k++] = v.z; }
      for (const L of Object.values(outfit.worn)) if (L.springNodes) (springPos[L.name] ??= []).push(L.springNodes.map(n => n.getWorldPosition(v).toArray()));
    }
    await post('dump/positions_' + tag, D);
  };
  if (cfg.dump) { await dump('tucked'); if (ARCH === 'a') { outfit.put(outfit.store.top_untucked); await dump('untucked'); outfit.put(outfit.store.top); } }
  // 5. Pictures.
  for (const s of cfg.shots) {
    if (s.arch && s.arch !== ARCH) continue;
    if (s.top && ARCH === 'a') outfit.put(outfit.store[s.top]);
    if (s.off) outfit.show(s.off, false);
    place(camera, s); outfit.seek(0); for (let i = 0; i < Math.round(s.frame / FPS * 60); i++) outfit.step(1 / 60);
    if (ARCH === 'b') for (const L of Object.values(outfit.worn)) L.vertexCache.apply(s.frame);
    frame(); frame(); await post('shot/' + s.name, await new Promise(ok => gl.domElement.toBlob(ok, 'image/png')));
    if (s.off) outfit.show(s.off, true);
    if (s.top && ARCH === 'a') outfit.put(outfit.store.top);
  }
  const dbg = ctx.getExtension('WEBGL_debug_renderer_info'), tex = t => t?.image ? [t.image.width, t.image.height] : null;
  await post('done', JSON.stringify({ method: METHOD, webgl_version: ctx.getParameter(ctx.VERSION), is_webgl2: ctx instanceof WebGL2RenderingContext, renderer: dbg ? ctx.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : ctx.getParameter(ctx.RENDERER), user_agent: navigator.userAgent,
    three_revision: THREE.REVISION, size_px: [gl.domElement.width, gl.domElement.height], load_ms, body_shown: cfg.body, loops_ms_per_frame: loops, ms_per_frame_sustained: pct(loops, 0.5), animation_update_ms_median: pct(up, 0.5), 
    paced: { frames: gaps.length, interval_ms_median: pct(gaps, 0.5), interval_ms_p95: pct(gaps, 0.95), over_20_ms_pct: 100 * gaps.filter(x => x > 20).length / gaps.length }, ...draw,
    plain_frame_ms: stat(plain), toggle, swap, triangles_drawn: counts, dumped, spring_positions: springPos,
    layers: Object.fromEntries(Object.values(outfit.worn).map(l => { const m = l.meshes[0].o.material; return [l.name, { triangles: l.triangles, masked: l.hidden, mask_probes_checked: l.probes ?? 0, bones: l.skeleton?.bones.length ?? 0, spring_bones: l.springNodes?.length ?? 0, shares_body_skeleton: !!l.skeleton && l.skeleton.bones.some(b => outfit.joints[b.name] === b),
      spring_solver: l.springs ? 'live in JS' : l.vertexCache ? 'none' : 'baked in the clip', cache_bytes: l.vertexCache?.i16.byteLength ?? 0, cache_frames: l.vertexCache ? FRAMES : 0, type: m.type, sheen: m.sheen, ao_intensity: m.aoMapIntensity, map: tex(m.map), normalMap: tex(m.normalMap) }]; })) }));
}

function Driver({ assets }) {
  const get = useThree(s => s.get), started = useRef(false), p = assets.outfit;
  useFrame((_, dt) => { if (!CAPTURE) p.step(Math.min(dt, 0.05)); });
  useEffect(() => {
    if (started.current) return; started.current = true;
    const s = get();
    if (CAPTURE) { capture(s, assets).catch(fail); return; }
    place(s.camera, cfg.timing_view); const c = new OrbitControls(s.camera, s.gl.domElement); c.target.set(...cfg.timing_view.target); c.update(); return () => c.dispose();
  }, []);
  return <primitive object={p.group} />;
}

function Panel({ outfit }) {
  const [, redraw] = useState(0), again = f => async () => { await f(); redraw(n => n + 1); };
  const box = { position: 'fixed', left: 12, top: 12, padding: '8px 12px', background: '#fffd', font: '14px system-ui' };
  const swap = async () => { const n = outfit.worn.top.name === 'top' ? 'top_untucked' : 'top'; let L = outfit.store[n]; if (!L) { L = await loadGarment(n, outfit.rules); outfit.bind(L); } outfit.put(L); };
  return <div style={box}><b>{METHOD}</b>
    {Object.values(outfit.worn).map(l => <label key={l.name} style={{ display: 'block' }}><input type="checkbox" checked={l.root.visible} onChange={again(() => outfit.show(l.slot, !l.root.visible))} /> {l.name} ({l.triangles - l.hidden} of {l.triangles} triangles drawn)</label>)}
    <label style={{ display: 'block' }}><input type="checkbox" checked={outfit.masking} onChange={again(() => { outfit.masking = !outfit.masking; outfit.refresh(); })} /> occlusion mask</label>
    {ARCH === 'a' && <button onClick={again(swap)}>tucked / untucked</button>}</div>;
}

function App() {
  const assets = useAssets(), [w, h] = cfg.size;
  return <><div style={CAPTURE ? { width: w, height: h } : { width: '100vw', height: '100vh' }}>
    <Canvas frameloop={CAPTURE ? 'never' : 'always'} dpr={CAPTURE ? 1 : [1, 2]} shadows="percentage" gl={{ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: cfg.exposure }}>
      <Studio />{assets && <Driver assets={assets} />}
    </Canvas></div>{assets && !CAPTURE && <Panel outfit={assets.outfit} />}</>;
}
createRoot(document.getElementById('root')).render(<App />);
