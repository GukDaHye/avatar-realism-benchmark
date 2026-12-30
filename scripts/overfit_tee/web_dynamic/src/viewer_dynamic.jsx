// React Three Fiber player of the moving tee. Look (light, tone mapping, camera convention) = web_verify/src/viewer.jsx.
// ?method=physics1_live   skinned GLB, body clip from an AnimationMixer, spring bones solved in JS every frame
// ?method=physics1_baked  same GLB, spring tracks of the clip instead of the solver
// ?method=physics2_cache  base GLB + int16 vertex cache, normals computed in JS every frame
import { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { SpringBones, VertexCache } from './cloth.js';

const q = new URLSearchParams(location.search), METHOD = q.get('method') || 'physics1_live', CAPTURE = q.get('capture') === '1';
const cfg = await (await fetch('config.json')).json();
const post = (path, body) => fetch(path, { method: 'POST', body });
const fail = e => { console.error(e); post('error', String(e?.stack || e)); };
window.addEventListener('error', e => fail(e.error || e.message));
window.addEventListener('unhandledrejection', e => fail(e.reason));
const loader = new GLTFLoader().setDRACOLoader(new DRACOLoader().setDecoderPath('draco/'));
const FPS = 24, FRAMES = 24;

class Player {
  constructor(tee, body, cache) {
    this.tee = tee.scene; this.body = body?.scene; this.t = 0; this.mixers = [];
    if (body) { const m = new THREE.AnimationMixer(body.scene); m.clipAction(body.animations[0]).play(); this.mixers.push(m); }
    if (cache) this.cache = new VertexCache(tee.scene, ...cache);
    else {
      let spec; tee.scene.traverse(o => { spec ??= o.userData?.springBones; o.frustumCulled = false; if (o.isSkinnedMesh) this.skeleton ??= o.skeleton; });
      this.names = spec.bones.map(b => b.name);
      const clip = tee.animations[0], live = METHOD === 'physics1_live';
      if (live) { this.springs = new SpringBones(tee.scene, spec); clip.tracks = clip.tracks.filter(t => !this.names.some(n => t.name.startsWith(n))); }
      const m = new THREE.AnimationMixer(tee.scene); m.clipAction(clip).play(); this.mixers.push(m);
    }
    body?.scene.traverse(o => { o.frustumCulled = false; });
    this.seek(0);
  }
  pose(t, dt) {                                      // t in seconds
    for (const m of this.mixers) m.setTime(t % 1);
    if (this.cache) this.cache.apply((t % 1) * FPS);
    if (this.springs) { this.tee.updateMatrixWorld(true); this.springs.update(dt); }
  }
  seek(t) { this.t = t; this.springs?.reset(); this.pose(t, 0); }
  step(dt) { this.t += dt; this.pose(this.t, dt); }
}

function useAssets() {
  const [a, set] = useState(null);
  useEffect(() => { (async () => {
    const t0 = performance.now(), isCache = METHOD === 'physics2_cache';
    const bin = async u => (await fetch(u)).arrayBuffer();
    const man = isCache && await (await fetch('cache/manifest.json')).json();
    const [tee, body, c, tri] = await Promise.all([loader.loadAsync(isCache ? 'cache/' + man.base_glb : 'physics1.glb'), cfg.body ? loader.loadAsync('body.glb') : null, isCache ? bin('cache/' + man.cache) : null, isCache ? bin('cache/' + man.topology) : null]);
    const load_ms = performance.now() - t0;
    set({ player: new Player(tee, body, isCache && [man, new Int16Array(c), new Uint16Array(tri)]), load_ms });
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
      shadow-mapSize={[2048, 2048]} shadow-radius={6} shadow-bias={-0.0004} shadow-normalBias={0.004} shadow-camera-left={-0.9} shadow-camera-right={0.9} shadow-camera-top={0.8} shadow-camera-bottom={-0.8} shadow-camera-near={1} shadow-camera-far={5} />
    <directionalLight target={target} intensity={cfg.back_intensity} position={[-1.7, 3, -2.2]} /></>;
}

function place(cam, v) {
  const a = THREE.MathUtils.degToRad(v.az), d = v.span / 2 / Math.tan(THREE.MathUtils.degToRad(cfg.fov) / 2);
  cam.position.set(v.target[0] + d * Math.sin(a), v.target[1], v.target[2] + d * Math.cos(a));
  cam.fov = cfg.fov; cam.near = 0.02; cam.far = 20; cam.updateProjectionMatrix(); cam.lookAt(...v.target); cam.updateMatrixWorld();
}
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor((s.length - 1) * p)]; };

async function capture(state, { player, load_ms }) {
  const { gl, scene, camera, advance } = state, ctx = gl.getContext(), px = new Uint8Array(4);
  const frame = () => advance(performance.now()), finish = () => ctx.readPixels(0, 0, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, px);  // blocks until the GPU is done
  const meshes = []; player.tee.traverse(o => o.isMesh && meshes.push(o));
  place(camera, cfg.timing_view); await gl.compileAsync(scene, camera);
  for (let i = 0; i < 4; i++) { frame(); finish(); }
  // 1. Sustained playback: 1-second loops of 60 displayed frames, clip + solver / cache + render, one GPU sync per loop, no vsync.
  const DT = 1 / 60, loops = [], cpu = [], up = [];
  player.seek(0);
  for (let l = 0; l < cfg.loops + 2; l++) {
    const s = performance.now();
    for (let i = 0; i < 60; i++) { player.step(DT); frame(); }
    finish(); if (l > 1) loops.push((performance.now() - s) / 60);
  }
  for (let i = 0; i < 240; i++) { const s = performance.now(); player.step(DT); const m = performance.now(); frame(); if (i >= 60) { up.push(m - s); cpu.push(performance.now() - s); } }
  finish();
  const draw = { draw_calls: gl.info.render.calls, triangles: gl.info.render.triangles };
  // 2. Paced by the display: what a page really gets.
  const gaps = await new Promise(ok => { const g = []; let last = 0; const tick = n => { if (last) { g.push(n - last); player.step(Math.min(n - last, 50) / 1000); } last = n; frame(); g.length < cfg.paced_frames ? requestAnimationFrame(tick) : ok(g); }; requestAnimationFrame(tick); });
  // 3. Geometry exactly as displayed, for the clipping test: all 24 frames, driven at 120 Hz.
  const v = new THREE.Vector3(), total = meshes.reduce((n, o) => n + o.geometry.attributes.position.count, 0), dump = new Float32Array(FRAMES * total * 3); let k = 0, springPos = null;
  player.seek(0); if (player.names) springPos = [];
  for (let f = 0; f < FRAMES; f++) {
    if (f) for (let i = 0; i < 5; i++) player.step(1 / 120);
    if (player.cache) player.cache.apply(f);
    player.tee.updateMatrixWorld(true);
    for (const o of meshes) for (let i = 0; i < o.geometry.attributes.position.count; i++) { o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld); dump[k++] = v.x; dump[k++] = v.y; dump[k++] = v.z; }
    if (springPos) springPos.push(player.names.map(n => player.tee.getObjectByName(n).getWorldPosition(v).toArray()));
  }
  await post('dump/positions', dump);
  const idx = []; let off = 0; for (const o of meshes) { for (const i of o.geometry.index.array) idx.push(i + off); off += o.geometry.attributes.position.count; }
  await post('dump/index', new Uint32Array(idx));
  // 4. Pictures.
  for (const s of cfg.shots) {
    place(camera, s); player.seek(0); for (let i = 0; i < Math.round(s.frame / FPS * 60); i++) player.step(1 / 60);
    if (player.cache) player.cache.apply(s.frame);
    frame(); frame(); await post('shot/' + s.name, await new Promise(ok => gl.domElement.toBlob(ok, 'image/png')));
  }
  const dbg = ctx.getExtension('WEBGL_debug_renderer_info'), std = meshes[0].material, tex = t => t?.image ? [t.image.width, t.image.height] : null;
  await post('done', JSON.stringify({ method: METHOD, webgl_version: ctx.getParameter(ctx.VERSION), is_webgl2: ctx instanceof WebGL2RenderingContext, renderer: dbg ? ctx.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : ctx.getParameter(ctx.RENDERER), user_agent: navigator.userAgent,
    three_revision: THREE.REVISION, size_px: [gl.domElement.width, gl.domElement.height], load_ms, body_shown: !!player.body, loops_ms_per_frame: loops, ms_per_frame_sustained: pct(loops, 0.5), animation_update_ms_median: pct(up, 0.5), animation_update_ms_p95: pct(up, 0.95), cpu_frame_ms_median: pct(cpu, 0.5),
    paced: { frames: gaps.length, interval_ms_median: pct(gaps, 0.5), interval_ms_p95: pct(gaps, 0.95), over_20_ms_pct: 100 * gaps.filter(x => x > 20).length / gaps.length }, ...draw,
    tee_bones: player.skeleton?.bones.length ?? 0, spring_bones: player.names?.length ?? 0, spring_solver: player.springs ? 'live in JS' : player.names ? 'baked in the clip' : 'none', spring_positions: springPos, tee_vertices: total, tee_triangles: idx.length / 3,
    cache_bytes: player.cache ? player.cache.i16.byteLength : 0, material: { type: std.type, sheen: std.sheen, map: tex(std.map), normalMap: tex(std.normalMap), aoMap: tex(std.aoMap) } }));
}

function Driver({ assets }) {
  const get = useThree(s => s.get), started = useRef(false), p = assets.player;
  useFrame((_, dt) => { if (!CAPTURE) p.step(Math.min(dt, 0.05)); });
  useEffect(() => {
    if (started.current) return; started.current = true;
    for (const r of [p.tee, p.body]) r?.traverse(o => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; for (const m of [o.material.map, o.material.normalMap]) if (m) m.anisotropy = 8; } });
    const s = get();
    if (CAPTURE) { capture(s, assets).catch(fail); return; }
    place(s.camera, cfg.timing_view); const c = new OrbitControls(s.camera, s.gl.domElement); c.target.set(...cfg.timing_view.target); c.update(); return () => c.dispose();
  }, []);
  return <><primitive object={p.tee} />{p.body && <primitive object={p.body} />}</>;
}

function App() {
  const assets = useAssets(), [w, h] = cfg.size;
  return <div style={CAPTURE ? { width: w, height: h } : { width: '100vw', height: '100vh' }}>
    <Canvas frameloop={CAPTURE ? 'never' : 'always'} dpr={CAPTURE ? 1 : [1, 2]} shadows="percentage" gl={{ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: cfg.exposure }}>
      <Studio />{assets && <Driver assets={assets} />}
    </Canvas></div>;
}
createRoot(document.getElementById('root')).render(<App />);
