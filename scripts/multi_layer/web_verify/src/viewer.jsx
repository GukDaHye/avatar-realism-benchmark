// React Three Fiber viewer for /verify: mannequin + one to three separate garment layer GLBs, RoomEnvironment, ACES Filmic, soft key.
// Runtime occlusion mask: triangles of an inner layer are left out of its index buffer while the layer that hides them is worn.
// Capture mode (?capture=1): fixed views, layer id pictures, frame times, toggle and swap latency; everything is POSTed to the server.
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

async function loadLayer(name) {
  const g = await loader.loadAsync(`/layer/${name}.glb`), parts = [];
  g.scene.traverse(o => { if (o.isMesh) { const a = g.parser.associations.get(o); parts.push([a.meshes, a.primitives ?? 0, o]); } });
  parts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);                                  // same triangle numbering as ml_common.glb_triangles
  let first = 0;
  const meshes = parts.map(([, , o]) => {
    const full = o.geometry.index, m = { o, full, first, n: full.count / 3 };
    first += m.n; o.castShadow = o.receiveShadow = true;
    for (const k of ['map', 'normalMap']) if (o.material[k]) o.material[k].anisotropy = 8;
    return m;
  });
  const L = { name, root: g.scene, meshes, triangles: first, cache: new Map(), rule: cfg.occlusion?.layers?.[name] };
  if (L.rule) {                                                                       // a mask made for another file must fail, not hide wrong cloth
    if (L.rule.web_triangle_count !== first) throw new Error(`${name}: mask is for ${L.rule.web_triangle_count} triangles, file has ${first}`);
    const c = new THREE.Vector3(), p = new THREE.Vector3();
    for (const [i, want] of L.rule.web_probes) {
      const m = meshes.find(m => i >= m.first && i < m.first + m.n); c.set(0, 0, 0);
      for (let k = 0; k < 3; k++) c.add(p.fromBufferAttribute(m.o.geometry.attributes.position, m.full.getX((i - m.first) * 3 + k)));
      if (c.divideScalar(3).distanceTo(p.set(...want)) > 1e-3) throw new Error(`${name}: occlusion mask does not match this file (triangle ${i})`);
    }
  }
  return L;
}

// Index buffers for the layers worn now. Each combination is built once and kept.
function applyMasks(layers, masking = true) {
  const worn = Object.values(layers).filter(l => l.root.visible).map(l => l.name);
  for (const L of Object.values(layers)) {
    const by = masking && L.rule ? Object.keys(L.rule.hidden_by).filter(k => worn.includes(k)).sort() : [], key = by.join('+');
    if (!L.cache.has(key)) {
      const hide = new Uint8Array(L.triangles);
      for (const k of by) for (const [a, n] of L.rule.hidden_by[k].web_triangle_ranges) hide.fill(1, a, a + n);
      L.cache.set(key, { hidden: hide.reduce((x, y) => x + y, 0), index: L.meshes.map(m => {
        if (!by.length) return m.full;
        const out = new m.full.array.constructor(m.full.count); let j = 0;
        for (let i = 0; i < m.n; i++) if (!hide[m.first + i]) for (let k = 0; k < 3; k++) out[j++] = m.full.array[i * 3 + k];
        return new THREE.BufferAttribute(out.slice(0, j), 1);
      }) });
    }
    const c = L.cache.get(key); L.hidden = c.hidden;
    L.meshes.forEach((m, i) => m.o.geometry.setIndex(c.index[i]));
  }
}

function dispose(L) {
  for (const { o } of L.meshes) { o.geometry.dispose(); for (const v of Object.values(o.material)) if (v?.isTexture) { v.image?.close?.(); v.dispose(); } o.material.dispose(); }
}

function useAssets() {
  const [a, set] = useState(null);
  useEffect(() => {
    const t0 = performance.now();
    Promise.all([Promise.all(cfg.layers.map(loadLayer)), cfg.mannequin ? loader.loadAsync('/mannequin.glb') : null]).then(([ls, m]) => {
      const layers = Object.fromEntries(ls.map(l => [l.name, l]));
      m?.scene.traverse(o => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
      applyMasks(layers); set({ layers, mannequin: m?.scene, load_ms: performance.now() - t0 });
    }).catch(fail);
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
      shadow-camera-left={-1.05} shadow-camera-right={1.05} shadow-camera-top={1.05} shadow-camera-bottom={-1.05}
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

async function capture(state, assets, group) {
  const { gl, scene, camera, advance } = state, ctx = gl.getContext(), layers = assets.layers;
  const px = new Uint8Array(4), frame = () => advance(performance.now());
  const finish = () => ctx.readPixels(0, 0, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, px);  // blocks until the GPU is done
  const shot = async name => {
    frame();
    const blob = await new Promise(ok => gl.domElement.toBlob(ok, 'image/png'));     // drawing buffer is preserved
    await post('/shot/' + name, blob);
  };
  const views = {};
  await gl.compileAsync(scene, camera);
  for (const v of cfg.views) {
    place(camera, v);
    for (let i = 0; i < 3; i++) { frame(); finish(); }                              // uploads textures and shadow map
    if (cfg.shots) await shot(v.name);
    // Sustained cost: batches of frames with one GPU sync at the end, no vsync, shadow map redrawn every frame.
    const N = 60, batch = [];
    for (let i = 0; i < 5; i++) { const s = performance.now(); for (let k = 0; k < N; k++) frame(); finish(); if (i) batch.push((performance.now() - s) / N); }
    views[v.name] = { draw_calls: gl.info.render.calls, triangles: gl.info.render.triangles, ms_per_frame: median(batch), ms_per_frame_min_max: [Math.min(...batch), Math.max(...batch)] };
  }
  const hidden = Object.fromEntries(Object.values(layers).map(l => [l.name, l.hidden]));

  // Latency of a click, until the GPU has finished the new picture. Toggle: hide or show a loaded layer and rebuild the masks.
  place(camera, cfg.views[0]);
  const timed = async f => { finish(); const s = performance.now(); await f(); frame(); finish(); return performance.now() - s; };
  const toggle = {}, swap = {};
  for (const L of Object.values(layers)) {
    const t = [];
    for (let i = 0; i < 10; i++) t.push(await timed(() => { L.root.visible = !L.root.visible; for (const l of Object.values(layers)) l.cache.clear(); applyMasks(layers); }));
    toggle[L.name] = median(t);
  }
  // Swap: fetch from the local server, Draco decode, image decode, texture upload, masks, first frame. The old layer is disposed.
  for (const name of Object.keys(layers)) {
    const t = [];
    for (let i = 0; i < 3; i++) t.push(await timed(async () => {
      const L = await loadLayer(name), old = layers[name];
      group.remove(old.root); group.add(L.root); layers[name] = L; dispose(old); applyMasks(layers);
    }));
    swap[name] = median(t);
  }

  if (cfg.shots) {  // layer ids from the same cameras: top red, bottom green, jacket blue, body black
    const keep = [], bg = scene.background, colour = { top: '#f00', bottom: '#0f0', jacket: '#00f' };
    const flat = (root, c) => root?.traverse(o => { if (o.isMesh) { keep.push([o, o.material]); o.material = new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide, toneMapped: false }); } });
    for (const L of Object.values(layers)) flat(L.root, colour[L.name]);
    flat(assets.mannequin, '#000'); scene.background = new THREE.Color('#000');
    for (const v of cfg.views) { place(camera, v); await shot('id_' + v.name); }
    for (const [o, m] of keep) o.material = m; scene.background = bg;
  }
  const dbg = ctx.getExtension('WEBGL_debug_renderer_info'), tex = t => t?.image ? [t.image.width, t.image.height] : null;
  await post('/done', JSON.stringify({
    webgl_version: ctx.getParameter(ctx.VERSION), is_webgl2: ctx instanceof WebGL2RenderingContext,
    renderer: dbg ? ctx.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : ctx.getParameter(ctx.RENDERER), user_agent: navigator.userAgent,
    three_revision: THREE.REVISION, r3f: true, tone_mapping: gl.toneMapping === THREE.ACESFilmicToneMapping ? 'ACESFilmic' : String(gl.toneMapping),
    exposure: gl.toneMappingExposure, output_color_space: gl.outputColorSpace, size_px: [gl.domElement.width, gl.domElement.height],
    load_ms: assets.load_ms, gpu_textures: gl.info.memory.textures, views, toggle_ms: toggle, swap_ms: swap, masked_triangles: hidden,
    layers: Object.fromEntries(Object.values(layers).map(l => { const m = l.meshes[0].o.material; return [l.name, { triangles: l.triangles, type: m.type, sheen: m.sheen, sheenColor: m.sheenColor?.toArray(),
      roughness: m.roughness, metalness: m.metalness, map: tex(m.map), normalMap: tex(m.normalMap), roughnessMap: tex(m.roughnessMap), aoMap: tex(m.aoMap) }]; })),
  }));
}

function Driver({ assets }) {
  const get = useThree(s => s.get), started = useRef(false), group = useRef();
  useEffect(() => {
    if (started.current) return; started.current = true;
    const s = get();
    if (CAPTURE) { capture(s, assets, group.current).catch(fail); return; }
    place(s.camera, cfg.views[0]);
    const c = new OrbitControls(s.camera, s.gl.domElement); c.target.set(...cfg.views[0].target); c.update();
    return () => c.dispose();
  }, []);
  return <><group ref={group}>{Object.values(assets.layers).map(l => <primitive key={l.name} object={l.root} />)}</group>{assets.mannequin && <primitive object={assets.mannequin} />}</>;
}

function Panel({ assets }) {
  const [, redraw] = useState(0), [masking, setMasking] = useState(true), L = assets.layers;
  const box = { position: 'fixed', left: 12, top: 12, padding: '8px 12px', background: '#fffd', font: '14px system-ui' };
  return <div style={box}>
    {Object.values(L).map(l => <label key={l.name} style={{ display: 'block' }}><input type="checkbox" checked={l.root.visible}
      onChange={() => { l.root.visible = !l.root.visible; applyMasks(L, masking); redraw(n => n + 1); }} /> {l.name} ({l.triangles - l.hidden} triangles drawn)</label>)}
    <label><input type="checkbox" checked={masking} onChange={() => { applyMasks(L, !masking); setMasking(!masking); }} /> occlusion mask</label></div>;
}

function App() {
  const assets = useAssets();
  const [w, h] = cfg.size;
  return <><div style={CAPTURE ? { width: w, height: h } : { width: '100vw', height: '100vh' }}>
    <Canvas frameloop={CAPTURE ? 'never' : 'always'} dpr={CAPTURE ? 1 : [1, 2]} shadows="percentage"
      gl={{ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: cfg.exposure }}>
      <Studio />{assets && <Driver assets={assets} />}
    </Canvas></div>{assets && !CAPTURE && <Panel assets={assets} />}</>;
}
createRoot(document.getElementById('root')).render(<App />);
