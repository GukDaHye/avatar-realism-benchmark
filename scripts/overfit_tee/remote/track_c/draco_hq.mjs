// Draco with finer texture coordinates than tools/draco/draco_glb.mjs: 12 bits are half a texel at 2048 px, visible in thin script strokes.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRDracoMeshCompression } from '@gltf-transform/extensions';
import draco3d from 'draco3dgltf';
const [src, dst] = process.argv.slice(2);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'draco3d.decoder': await draco3d.createDecoderModule(), 'draco3d.encoder': await draco3d.createEncoderModule() });
const doc = await io.read(src);
doc.createExtension(KHRDracoMeshCompression).setRequired(true).setEncoderOptions({ method: KHRDracoMeshCompression.EncoderMethod.EDGEBREAKER, encodeSpeed: 1, decodeSpeed: 5,
  quantizationBits: { POSITION: 15, NORMAL: 11, TEX_COORD: 15, COLOR: 8, GENERIC: 12 } });
await io.write(dst, doc);
