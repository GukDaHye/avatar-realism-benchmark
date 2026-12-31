// decode.mjs in.glb out.glb ...   the finished Draco files as plain GLB, for measuring what is really shipped
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRDracoMeshCompression } from '@gltf-transform/extensions';
import draco3d from 'draco3dgltf';
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'draco3d.decoder': await draco3d.createDecoderModule() });
const f = process.argv.slice(2);
for (let i = 0; i < f.length; i += 2) { const d = await io.read(f[i]); d.getRoot().listExtensionsUsed().filter(e => e.extensionName === KHRDracoMeshCompression.EXTENSION_NAME).forEach(e => e.dispose()); await io.write(f[i + 1], d); }
