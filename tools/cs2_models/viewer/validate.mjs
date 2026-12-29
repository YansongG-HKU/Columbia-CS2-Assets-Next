import {readFile,writeFile,rename,stat} from 'node:fs/promises';
import {resolve,join,dirname} from 'node:path';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import validator from 'gltf-validator';

const hash=b=>createHash('sha256').update(b).digest('hex');
const requireThat=(ok,why)=>{if(!ok)throw new Error(why);};
const tools=validator.version();

function block(text,tag,id){
  const begin='<script type="'+tag+'" id="'+id+'">';
  const at=text.indexOf(begin);
  requireThat(at>=0,'Missing '+id);
  const end=text.indexOf('</script>',at+begin.length);
  requireThat(end>=0,'Truncated '+id);
  return text.slice(at+begin.length,end);
}
async function validateBinary(bytes,image,frame,page,key){
    const result=await validator.validateBytes(new Uint8Array(bytes.buffer,bytes.byteOffset,bytes.length),{
      uri:key+'.glb',format:'glb',maxIssues:100,writeTimestamp:false,
      externalResourceFunction:async uri=>{
        requireThat(uri===frame.texture+'.png','Unknown resource '+uri);
        return new Uint8Array(image.buffer,image.byteOffset,image.length);
      }
    });
    const {numErrors,numWarnings,numInfos,numHints,messages,truncated}=result.issues;
    if(numErrors||numWarnings||truncated)console.log(key,messages.slice(0,6));
    requireThat(!numErrors&&!numWarnings&&!truncated,'Khronos validation failed '+page+' '+key);
    const total=frame.meshes.reduce((n,m)=>n+m.triangles,0);
    requireThat(result.info.totalTriangleCount===total,'Triangle count mismatch '+key);
    return {sha256:frame.glb,texture:frame.texture,triangles:total,
      errors:numErrors,warnings:numWarnings,infos:numInfos,hints:numHints,
      codes:Array.from(new Set(messages.map(m=>m.code))).sort()};
 }
async function verify(page,expected,id){
  const raw=await readFile(page);
  const digest=hash(raw);
  if(expected)requireThat(digest===expected.sha256&&raw.length===expected.bytes,'Page changed '+page);
  const text=raw.toString('utf8');
  const data=JSON.parse(block(text,'application/json','manifest'));
  if(id)requireThat(data.id===id,'Unexpected asset key');
  const decode=name=>Buffer.from(block(text,'application/octet-stream','chunk-'+name),'base64');
  const records={};
  for(const [key,frame] of Object.entries(data.frames)){
    const image=decode(frame.texture);
    requireThat(hash(image)===frame.texture,'Base colour changed');
    const bytes=gunzipSync(decode(key),{maxOutputLength:128*1024*1024});
    requireThat(hash(bytes)===frame.glb&&bytes.length===frame.bytes,'Geometry changed');
    if(expected)requireThat(expected.stages[key]===frame.glb,'Unexpected tier');
    records[key]=await validateBinary(bytes,image,frame,page,key);
  }
  requireThat(Object.keys(records).sort().join(',')==='a0,a1,a2,b0,b1,b2','Wrong state count');
  return {sha256:digest,frames:records};
}

// Rehash instanced models and independently validate placement-only blocks.
async function verifyGroup(page,spec,key,models){
  const raw=await readFile(page),digest=hash(raw),text=raw.toString('utf8');
  requireThat(digest===spec.sha256&&raw.length===spec.bytes,'Assembly changed '+page);
  const data=JSON.parse(block(text,'application/json','manifest'));
  requireThat(data.id==='Groups/'+key&&data.asset===key,'Group id');
  const records={};
  const read=name=>Buffer.from(block(text,'application/octet-stream','chunk-'+name),'base64');
  const instances=data.assembly.members;
  const names=new Set(instances.map(x=>x.model));
  requireThat(new Set(instances.map(x=>x.label)).size===instances.length,'Duplicate placement');
  for(const item of instances){
    requireThat(Number.isInteger(item.yaw)&&item.positions.length===3&&
      item.positions.every(v=>v.length===3&&v.every(Number.isFinite)),'Position or yaw changed');
  }
  for(const [tag,frame] of Object.entries(data.frames)){
    const members={},validated={},totals={};
    const tier=Number(tag[1]);
    const changes=tag[0]==='q'?data.assembly.joins[tier].names:[];
    requireThat(Object.keys(frame.sources).length===names.size,'Missing or extra model');
    for(const name of names){
      const part=frame.sources[name],prior=models[data.project+'/'+name].frames['a'+tier];
      const image=read(part.texture);
      const glb=gunzipSync(read(part.block),{maxOutputLength:128*1024*1024});
      requireThat(prior.texture===part.texture&&part.texture===hash(image),'Different assembly texture');
      requireThat(part.glb===hash(glb)&&part.bytes===glb.length&&spec.stages[tag][name]===part.glb,'Stream changed');
      if(changes.includes(name)){
        requireThat(part.glb!==prior.sha256,'Expected a distinct joint');
        validated[name]=await validateBinary(glb,image,part,page,name+'-'+tag);
        totals[name]=validated[name].triangles;
      }else{
        requireThat(part.glb===prior.sha256&&prior.errors===0&&prior.warnings===0,'Different assembly geometry');
        totals[name]=prior.triangles;
      }
      members[name]=part.glb;
    }
    const triangles=instances.reduce((sum,x)=>sum+totals[x.model],0);
    requireThat(triangles===frame.meshes.reduce((s,m)=>s+m.triangles,0),'Incorrect placement count');
    records[tag]={members,triangles,validated};
  }
  const expected=data.assembly.joins?'a0,a1,a2,q0,q1,q2':'a0,a1,a2';
  requireThat(Object.keys(records).sort().join(',')===expected,'Assembly tier count');
  return {sha256:digest,frames:records};
}

const arg=process.argv[2];
if(!arg)throw new Error('Pass the spatial directory or an individual page');
const target=resolve(arg);
if((await stat(target)).isFile()){
  console.log(JSON.stringify(await verify(target),null,2));
}else{
  const path=join(target,'pages.json'),output=join(target,'validation.json');
  const initial=await readFile(path);
  const index=JSON.parse(initial);
  const report={index:hash(initial),validator:tools,models:{},groups:{}};
  const tmp=join(target,'validation.partial.json');
  try{
    const pending=JSON.parse(await readFile(tmp,'utf8'));
    if(pending.validator===tools&&pending.index===report.index)report.models=pending.models;
  }catch(error){if(error.code!=='ENOENT')throw error;}
  for(const [id,spec] of Object.entries(index.models)){
    const page=resolve(dirname(target),spec.path);
    requireThat(dirname(dirname(page))===target&&page.endsWith('.html'),'Invalid page path');
    if(report.models[id]?.sha256===spec.sha256&&hash(await readFile(page))===spec.sha256)continue;
    report.models[id]=await verify(page,spec,id);
    await writeFile(tmp+'.writing',JSON.stringify(report));
    await rename(tmp+'.writing',tmp);
    console.log(id,'6 GLBs verified');
  }
  for(const [key,spec] of Object.entries(index.groups)){
    requireThat(spec.path==='spatial/Groups/'+key+'.html'&&/^[a-zA-Z0-9_]+$/.test(key),'Assembly path');
    report.groups[key]=await verifyGroup(join(target,'Groups',key+'.html'),spec,key,report.models);
    console.log(key,Object.keys(report.groups[key].frames).length,'assembly views verified');
  }
  requireThat(hash(await readFile(path))===report.index,'Index changed during validation');
  await writeFile(tmp,JSON.stringify(report,null,2)+'\n');
  await rename(tmp,output);
  const overlays=Object.values(report.groups).flatMap(g=>Object.values(g.frames)).reduce((n,f)=>n+Object.keys(f.validated).length,0);
  console.log('Checked',Object.keys(report.models).length*6,'single-model and',overlays,'placement-only GLBs with',tools);
}
