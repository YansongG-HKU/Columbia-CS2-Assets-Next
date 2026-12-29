import {build} from 'esbuild';
import {mkdir, copyFile, writeFile, readFile} from 'node:fs/promises';
import {resolve, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
const source=fileURLToPath(new URL('.',import.meta.url));
if (!process.argv[2]) throw new Error('Provide a dedicated output directory for the offline viewer');
const out=resolve(process.argv[2]);
await mkdir(out,{recursive:true});
const js=join(out,'orbit.js');
await build({absWorkingDir:source,entryPoints:['main.js'],outfile:js,bundle:true,format:'iife',platform:'browser',target:'es2022',minify:true,legalComments:'inline',charset:'utf8'});
await copyFile(join(source,'orbit.css'),join(out,'orbit.css'));
await copyFile(join(source,'node_modules/three/LICENSE'),join(out,'THREE-LICENSE.txt'));
const files={};
for(const name of ['orbit.js','orbit.css','THREE-LICENSE.txt']){
  files[name]=createHash('sha256').update(await readFile(join(out,name))).digest('hex');
}
await writeFile(join(out,'runtime.json'),JSON.stringify(files,null,2)+'\n');
console.log('Offline viewer ready',files);
