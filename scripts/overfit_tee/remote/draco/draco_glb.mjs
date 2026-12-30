// Draco for GLB files. The bpy wheel has no Draco bridge: it exports uncompressed files without failing and cannot import compressed ones.
//   draco-glb encode in.glb out.glb      KHR_draco_mesh_compression, 14-bit positions, 12-bit UVs, 10-bit normals
//   draco-glb decode in.glb out.glb      plain GLB for Blender (also copies files that were never compressed)
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRDracoMeshCompression } from '@gltf-transform/extensions';
import draco3d from 'draco3dgltf';
import fs from 'node:fs';
const [mode, src, dst] = process.argv.slice(2);
if (!['encode', 'decode'].includes(mode) || !dst) { console.error('usage: draco-glb encode|decode in.glb out.glb'); process.exit(2); }
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({
  'draco3d.decoder': await draco3d.createDecoderModule(), 'draco3d.encoder': await draco3d.createEncoderModule() });
const doc = await io.read(src);
const ext = doc.createExtension(KHRDracoMeshCompression);
if (mode === 'encode') ext.setRequired(true).setEncoderOptions({ method: KHRDracoMeshCompression.EncoderMethod.EDGEBREAKER, encodeSpeed: 1, decodeSpeed: 5,
  quantizationBits: { POSITION: 14, NORMAL: 10, TEX_COORD: 12, COLOR: 8, GENERIC: 12 } });
else ext.dispose();
await io.write(dst, doc);
console.log(JSON.stringify({ mode, in_bytes: fs.statSync(src).size, out_bytes: fs.statSync(dst).size }));
