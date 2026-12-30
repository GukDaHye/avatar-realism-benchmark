// React Three Fiber viewer for /verify: mannequin + garment GLB, RoomEnvironment, ACES Filmic, soft directional key.
// Capture mode (?capture=1): renders fixed views, reads the canvas back, times frames and POSTs everything to the server.
import { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Canvas, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const q = new URLSearchParams(location.search);
const cfg = await (await fetch('/config.json')).json();
const CAPTURE = q.get('capture') === '1';
const post = (path, body) => fetch(path, { method: 'POST', body });
const fail = e => { console.error(e); post('/error', String(e?.stack || e)); };
window.addEventListener('error', e => fail(e.error || e.message));
window.addEventListener('unhandledrejection', e => fail(e.reason));

const draco = new DRACOLoader().setDecoderPath('dist/draco/');
const loader = new GLTFLoader().setDRACOLoader(draco);

function useAssets() {
  const [a, set] = useState(null);
  useEffect(() => {
    const t0 = performance.now();
    Promise.all([loader.loadAsync('/garment.glb'), cfg.mannequin ? loader.loadAsync('/mannequin.glb') : null])
      .then(([g, m]) => set({ garment: g.scene, mannequin: m?.scene, load_ms: performance.now() - t0 })).catch(fail);
  }, []);
  return a;
}

function Studio() {
  const { gl, scene } = useThree();
  useEffect(() => {
    const p = new THREE.PMREMGenerator(gl), room = new RoomEnvironment(), rt = p.fromScene(room, 0.04);
    scene.environment = rt.texture; scene.environmentIntensity = cfg.env_intensity;
    scene.background = new THREE.Color(cfg.background);
    return () => { rt.dispose(); p.dispose(); };
  }, [gl, scene]);
  const target = useMemo(() => { const o = new THREE.Object3D(); o.position.set(0, 1.1, 0); return o; }, []);
  const [az, el] = cfg.key_az_el_deg.map(THREE.MathUtils.degToRad), d = 3;
  return <>
    <primitive object={target} />
    <directionalLight castShadow target={target} intensity={cfg.key_intensity} color="#ffffff"
      position={[d * Math.cos(el) * Math.sin(az), 1.1 + d * Math.sin(el), d * Math.cos(el) * Math.cos(az)]}
      shadow-mapSize={[2048, 2048]} shadow-radius={6} shadow-bias={-0.0004} shadow-normalBias={0.004}
      shadow-camera-left={-0.8} shadow-camera-right={0.8} shadow-camera-top={0.8} shadow-camera-bottom={-0.8}
      shadow-camera-near={1} shadow-camera-far={5} />
    {/* weak light from behind, no shadow: otherwise the back view has no fold shading */}
    <directionalLight target={target} intensity={cfg.back_intensity} position={[-1.7, 3, -2.2]} />
  </>;
}

function place(cam, v) {
  const a = THREE.MathUtils.degToRad(v.az), e = THREE.MathUtils.degToRad(v.el || 0), d = v.span / 2 / Math.tan(THREE.MathUtils.degToRad(cfg.fov) / 2);
  cam.position.set(v.target[0] + d * Math.cos(e) * Math.sin(a), v.target[1] + d * Math.sin(e), v.target[2] + d * Math.cos(e) * Math.cos(a));
  cam.fov = cfg.fov; cam.near = 0.02; cam.far = 20; cam.updateProjectionMatrix(); cam.lookAt(...v.target); cam.updateMatrixWorld();
}

const median = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const p95 = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor((s.length - 1) * 0.95)]; };

async function capture(state, assets) {
  const { gl, scene, camera, advance } = state, ctx = gl.getContext();
  const px = new Uint8Array(4), frame = () => advance(performance.now());
  const finish = () => ctx.readPixels(0, 0, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, px);  // blocks until the GPU is done
  const shot = async name => {
    frame();
    const blob = await new Promise(ok => gl.domElement.toBlob(ok, 'image/png'));     // drawing buffer is preserved
    await post('/shot/' + name, blob);
  };
  const views = {}, meshes = [];
  assets.garment.traverse(o => o.isMesh && meshes.push(o));
  await gl.compileAsync(scene, camera);
  for (const v of cfg.views) {
    place(camera, v);
    for (let i = 0; i < 3; i++) { frame(); finish(); }                              // uploads textures and shadow map
    await shot(v.name);
    views[v.name] = { draw_calls: gl.info.render.calls, triangles: gl.info.render.triangles };
    // Sustained cost: batches of frames with one GPU sync at the end; single-frame latency (a sync per frame) is a second
    // number. No vsync in either. Both vary between runs of the same file (2 to 18 ms seen), so compare repeated runs only.
    const N = 60, batch = [];
    for (let i = 0; i < 5; i++) { const s = performance.now(); for (let k = 0; k < N; k++) frame(); finish(); if (i) batch.push((performance.now() - s) / N); }
    const cpu = [], full = [];
    for (let i = 0; i < cfg.timed_frames; i++) { const s = performance.now(); frame(); cpu.push(performance.now() - s); finish(); full.push(performance.now() - s); }
    Object.assign(views[v.name], { ms_per_frame_sustained: median(batch), ms_per_frame_sustained_min_max: [Math.min(...batch), Math.max(...batch)],
      single_frame_latency_ms_median: median(full), single_frame_latency_ms_p95: p95(full), cpu_submit_ms_median: median(cpu) });
  }
  // Garment mask of the same cameras: flat white garment, black body.
  const keep = [], bg = scene.background;
  const flat = (root, c) => root?.traverse(o => { if (o.isMesh) { keep.push([o, o.material]); o.material = new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide, toneMapped: false }); } });
  flat(assets.garment, '#fff'); flat(assets.mannequin, '#000'); scene.background = new THREE.Color('#000');
  for (const v of cfg.views) { place(camera, v); await shot('mask_' + v.name); }
  for (const [o, m] of keep) o.material = m; scene.background = bg;

  const dbg = ctx.getExtension('WEBGL_debug_renderer_info'), tri = r => { let n = 0; r?.traverse(o => { if (o.isMesh) n += (o.geometry.index || o.geometry.attributes.position).count / 3; }); return n; };
  const std = meshes[0].material, tex = t => t?.image ? [t.image.width, t.image.height] : null;
  await post('/done', JSON.stringify({
    webgl_version: ctx.getParameter(ctx.VERSION), is_webgl2: ctx instanceof WebGL2RenderingContext,
    renderer: dbg ? ctx.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : ctx.getParameter(ctx.RENDERER), user_agent: navigator.userAgent,
    three_revision: THREE.REVISION, r3f: true, tone_mapping: gl.toneMapping === THREE.ACESFilmicToneMapping ? 'ACESFilmic' : String(gl.toneMapping),
    exposure: gl.toneMappingExposure, output_color_space: gl.outputColorSpace, size_px: [gl.domElement.width, gl.domElement.height],
    load_ms: assets.load_ms, garment_triangles: tri(assets.garment), mannequin_triangles: tri(assets.mannequin),
    gpu_textures: gl.info.memory.textures, timed_frames: cfg.timed_frames, views,
    garment_material: { type: std.type, sheen: std.sheen, roughness: std.roughness, metalness: std.metalness, side: std.side,
      map: tex(std.map), normalMap: tex(std.normalMap), roughnessMap: tex(std.roughnessMap), aoMap: tex(std.aoMap) },
  }));
}

function Driver({ assets }) {
  const get = useThree(s => s.get), started = useRef(false);
  useEffect(() => {
    if (started.current) return; started.current = true;
    const s = get();
    for (const r of [assets.garment, assets.mannequin]) r?.traverse(o => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; if (o.material.map) o.material.map.anisotropy = 8; if (o.material.normalMap) o.material.normalMap.anisotropy = 8; } });
    if (CAPTURE) { capture(s, assets).catch(fail); return; }
    place(s.camera, cfg.views[0]);
    const c = new OrbitControls(s.camera, s.gl.domElement); c.target.set(...cfg.views[0].target); c.update();
    return () => c.dispose();
  }, []);
  return <><primitive object={assets.garment} />{assets.mannequin && <primitive object={assets.mannequin} />}</>;
}

function App() {
  const assets = useAssets();
  const [w, h] = cfg.size;
  return <div style={CAPTURE ? { width: w, height: h } : { width: '100vw', height: '100vh' }}>
    <Canvas frameloop={CAPTURE ? 'never' : 'always'} dpr={CAPTURE ? 1 : [1, 2]} shadows="percentage"
      gl={{ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: cfg.exposure }}>
      <Studio />{assets && <Driver assets={assets} />}
    </Canvas></div>;
}
createRoot(document.getElementById('root')).render(<App />);
