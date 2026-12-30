// Mix-and-match preview page of the three-layer outfit. Light, tone mapping and camera = web_verify / web_dynamic.
import { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { loader, loadGarment, Outfit } from './outfit.js';

const LOOK = { exposure: 0.95, background: '#999999', env: 0.42, key: 1.9, back: 1.3, azEl: [38, 38], fov: 40 }, FPS = 24, rad = THREE.MathUtils.degToRad;
// The combined file leaves out inner cloth that is visible only from steeply above or below, so its orbit stops at 45 degrees up and 30 down.
const VIEWS = {
  outfit: { target: [0, 0.86, 0.02], span: 1.9, light: 1.1, up: 80, down: 60, near: 0.5, far: 5, pan: true },
  combined: { target: [0, 0, 0], span: 1.62, light: 0.356, up: 45, down: 30, near: 1, far: 4, pan: false },
};
const fail = e => { console.error(e); const n = document.getElementById('message'); n.textContent = 'The preview could not start: ' + (e?.message || e); n.hidden = false; };
window.addEventListener('error', e => fail(e.error || e.message));
window.addEventListener('unhandledrejection', e => fail(e.reason));

function Studio({ y }) {
  const { gl, scene } = useThree();
  useEffect(() => {
    const p = new THREE.PMREMGenerator(gl), rt = p.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = rt.texture; scene.environmentIntensity = LOOK.env; scene.background = new THREE.Color(LOOK.background);
    return () => { rt.dispose(); p.dispose(); };
  }, [gl, scene]);
  const target = useMemo(() => new THREE.Object3D(), []), [az, el] = LOOK.azEl.map(rad), d = 3;
  return <><primitive object={target} position={[0, y, 0]} />
    <directionalLight castShadow target={target} intensity={LOOK.key} position={[d * Math.cos(el) * Math.sin(az), y + d * Math.sin(el), d * Math.cos(el) * Math.cos(az)]}
      shadow-mapSize={[2048, 2048]} shadow-radius={6} shadow-bias={-0.0004} shadow-normalBias={0.004} shadow-camera-left={-1.05} shadow-camera-right={1.05} shadow-camera-top={1.05} shadow-camera-bottom={-1.05} shadow-camera-near={1} shadow-camera-far={5} />
    <directionalLight target={target} intensity={LOOK.back} position={[-1.7, y + 1.9, -2.2]} /></>;
}

function Stage({ app }) {
  const { gl, scene, camera, size } = useThree();
  useEffect(() => {
    const c = new OrbitControls(camera, gl.domElement);
    c.autoRotateSpeed = 2.4; c.addEventListener('start', () => { c.autoRotate = false; });
    Object.assign(app, { gl, scene, camera, controls: c });
    return () => c.dispose();
  }, [app, gl, scene, camera]);
  useEffect(() => { app.look?.(); }, [app, size]);
  useFrame((_, dt) => { if (app.playing && app.view === 'outfit') app.outfit?.step(Math.min(dt, 0.05)); app.controls?.update(dt); });
  return <primitive object={app.root} />;
}

function makeApp() {
  const app = { root: new THREE.Group(), view: 'outfit', playing: true, jacket: true, style: 'top', timings: {}, ready: false };
  app.look = (az = 0, el = 0, close = 1) => {
    if (!app.camera) return;
    const v = VIEWS[app.view], cam = app.camera, c = app.controls, d = v.span / 2 / close / Math.tan(rad(LOOK.fov) / 2) / Math.min(1, cam.aspect / 0.66);
    Object.assign(c, { minPolarAngle: rad(90 - v.up), maxPolarAngle: rad(90 + v.down), minDistance: v.near, maxDistance: Math.max(v.far, d), enablePan: v.pan });
    c.target.set(...v.target);
    cam.position.set(v.target[0] + d * Math.cos(rad(el)) * Math.sin(rad(az)), v.target[1] + d * Math.sin(rad(el)), v.target[2] + d * Math.cos(rad(el)) * Math.cos(rad(az)));
    cam.fov = LOOK.fov; cam.near = 0.02; cam.far = 20; cam.updateProjectionMatrix(); c.update();
  };
  const finished = () => { const x = app.gl.getContext(); app.gl.render(app.scene, app.camera); x.readPixels(0, 0, 1, 1, x.RGBA, x.UNSIGNED_BYTE, new Uint8Array(4)); };
  app.timed = async (name, f) => {                     // from the click until the GPU has finished the new picture
    const s = performance.now(); await f();
    if (!app.playing) app.outfit.pose(app.outfit.t, 0);
    finished(); (app.timings[name] ??= []).push(performance.now() - s);
  };
  app.load = async () => {
    const s = performance.now(), rules = await (await fetch('./occlusion_masks.json')).json();
    const [body, ...garments] = await Promise.all([loader.loadAsync('./body.glb'), ...['top', 'bottom', 'jacket'].map(n => loadGarment(n, rules))]);
    app.outfit = new Outfit(body, rules);
    for (const L of garments) { app.outfit.bind(L); app.outfit.put(L); }
    app.outfit.seek(0); app.root.add(app.outfit.group);
    while (!app.gl) await new Promise(ok => setTimeout(ok, 5));
    app.look(); finished(); app.timings.first_picture = [performance.now() - s]; app.ready = true;
  };
  app.setJacket = on => app.timed(on ? 'jacket_on' : 'jacket_off', () => { app.outfit.show('jacket', on); app.jacket = on; });
  app.setStyle = async n => {
    const known = app.outfit.store[n];
    await app.timed(known ? 'swap_loaded' : 'swap_first_load', async () => {
      const L = known || await loadGarment(n, app.outfit.rules);
      if (!known) app.outfit.bind(L);
      app.outfit.put(L); app.style = n;
    });
  };
  app.setPlaying = on => { app.playing = on; };
  app.setView = async v => {
    if (v === 'combined' && !app.combined) {
      const s = performance.now(), g = await loader.loadAsync('./outfit_3layer_combined.glb');
      g.scene.traverse(o => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; for (const k of ['map', 'normalMap']) if (o.material[k]) o.material[k].anisotropy = 8; } });
      app.combined = g.scene; app.combined.visible = false; app.root.add(g.scene); app.timings.combined_load = [performance.now() - s];
    }
    app.view = v; app.outfit.group.visible = v === 'outfit'; if (app.combined) app.combined.visible = v === 'combined';
    app.look(); app.controls.autoRotate = v === 'combined' && !matchMedia('(prefers-reduced-motion: reduce)').matches;
  };
  app.drawn = () => {
    if (app.view === 'outfit') return Object.values(app.outfit.worn).map(l => ({ name: l.name, drawn: app.outfit.drawn()[l.name], of: l.triangles }));
    const r = []; app.combined.children[0].children.forEach(n => { let k = 0; n.traverse(o => { if (o.isMesh) k += o.geometry.index.count / 3; }); r.push({ name: n.name.replace('ml_', ''), drawn: k, of: k }); }); return r;
  };
  return app;
}

const LABEL = { top: 'Tee, tucked in', top_untucked: 'Tee, untucked', bottom: 'Trousers', jacket: 'Jacket' };
const Pill = ({ label, children }) => <div className="pill" role="group" aria-label={label}><span>{label}</span>{children}</div>;

function App() {
  const app = useMemo(makeApp, []), [, redraw] = useState(0), [busy, setBusy] = useState('Loading the outfit…'), started = useRef(false);
  useEffect(() => {
    if (started.current) return; started.current = true;
    app.load().then(() => { setBusy(''); redraw(n => n + 1); }).catch(fail);
    window.preview = {                                 // read by the capture script; the page itself does not need it
      get ready() { return app.ready; }, get timings() { return app.timings; },
      state: () => ({ view: app.view, playing: app.playing, jacket: app.jacket, style: app.style, t: app.outfit.t, drawn: app.drawn(), body_visible: app.outfit.group.visible }),
      seek: f => { app.outfit.seek(0); for (let i = 0; i < Math.round(f / FPS * 60); i++) app.outfit.step(1 / 60); }, look: (...a) => { app.controls.autoRotate = false; app.look(...a); },
      springs: () => Object.fromEntries(Object.values(app.outfit.worn).map(l => [l.name, l.springNodes.map(n => n.position.toArray())])),
      info: () => { const x = app.gl.getContext(), d = x.getExtension('WEBGL_debug_renderer_info'); return { webgl_version: x.getParameter(x.VERSION), is_webgl2: x instanceof WebGL2RenderingContext, renderer: x.getParameter(d ? d.UNMASKED_RENDERER_WEBGL : x.RENDERER), three_revision: THREE.REVISION, user_agent: navigator.userAgent }; },
    };
  }, [app]);
  const run = (f, text = '') => async () => { setBusy(text || ' '); try { await f(); } catch (e) { fail(e); } setBusy(''); redraw(n => n + 1); };
  const off = !!busy, outfit = app.view === 'outfit';
  const choice = (id, on, text, f, wait, locked) => <button id={id} aria-pressed={on} disabled={off || locked} onClick={on ? undefined : run(f, wait)}>{text}</button>;
  return <><Canvas dpr={[1, 2]} shadows="percentage" camera={{ fov: LOOK.fov, position: [0, 0.86, 2.6] }} aria-label="3D preview, drag to orbit"
    gl={{ antialias: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: LOOK.exposure }}>
    <Studio y={VIEWS[app.view].light} /><Stage app={app} />
  </Canvas>
  <nav aria-label="Preview controls">
    <Pill label="View">{choice('view-outfit', outfit, 'Mix and match', () => app.setView('outfit'))}{choice('view-combined', !outfit, '3-layer combined standalone', () => app.setView('combined'), 'Loading the combined file…')}</Pill>
    <Pill label="Jacket">{choice('jacket-on', app.jacket, 'On', () => app.setJacket(true), '', !outfit)}{choice('jacket-off', !app.jacket, 'Off', () => app.setJacket(false), '', !outfit)}</Pill>
    <Pill label="Style">{choice('style-tucked', app.style === 'top', 'Tucked in', () => app.setStyle('top'), '', !outfit)}{choice('style-untucked', app.style !== 'top', 'Untucked', () => app.setStyle('top_untucked'), 'Loading the untucked tee…', !outfit)}</Pill>
    <Pill label="Motion">{choice('motion-play', app.playing, 'Play', () => app.setPlaying(true), '', !outfit)}{choice('motion-pause', !app.playing, 'Pause', () => app.setPlaying(false), '', !outfit)}</Pill>
  </nav>
  {busy.trim() && <p id="busy" role="status">{busy}</p>}
  {app.ready && <div id="counts"><table><caption>Triangles drawn</caption><tbody>{app.drawn().map(l => <tr key={l.name}><th scope="row">{LABEL[l.name]}</th><td>{l.drawn.toLocaleString('en')}{l.of !== l.drawn && ` of ${l.of.toLocaleString('en')}`}</td></tr>)}</tbody></table></div>}</>;
}
createRoot(document.getElementById('root')).render(<App />);
