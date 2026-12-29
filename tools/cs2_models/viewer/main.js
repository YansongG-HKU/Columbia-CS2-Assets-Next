import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';

const el=id=>document.getElementById(id);
const meta=JSON.parse(el('manifest').textContent);
const query=new URLSearchParams(location.hash.substring(1));
const stages=['近景','中景','远景'];
const labels={Win:'原生窗',Gls:'玻璃',Gra:'草地',Wat:'水面',Wim:'窗面',Body:'主体'};
const number=n=>n.toLocaleString('zh-CN');
const lo=new T.Vector3().fromArray(meta.bounds[0]),hi=new T.Vector3().fromArray(meta.bounds[1]);
const center=lo.clone().lerp(hi,.5);
const span=Math.max(.1,hi.distanceTo(lo));
const State={src:meta.assembly?.joins&&query.get('assembly')==='1'?'q':(!meta.assembly&&query.get('source')==='1'?'b':'a'),level:['1','2'].includes(query.get('lod'))?query.get('lod'):'0',style:query.get('sight')==='1'?'risk':'base'};
function readOutline(){
  const scope=query.get('scope'),az=query.get('az'),elevation=query.get('el');
  if(meta.assembly||!['body','whole'].includes(scope)||
      !/^(0|45|90|135|180|225|270|315)$/.test(az)||!/^(0|35|70)$/.test(elevation))return null;
  return {scope,az,el:elevation};
}
const outline=readOutline();
function directionFromAngles(azimuth,elevation){
  const a=azimuth*Math.PI/180,e=elevation*Math.PI/180;
  return new T.Vector3(Math.sin(a)*Math.cos(e),Math.sin(e),Math.cos(a)*Math.cos(e));
}
const key=()=>State.src+State.level;
const stage=()=>meta.frames[key()];
const dom=el('scene');
let renderer,controls,camera,scene,grid,meshRoot,observer,pickOutline;
let generation=0,dragStart=null,materialModes=[],highlights=[];
const riskColors=[0xdb8823,0xbb3747];

// Placements are four rotations about Y and translations in metres. The
// original scene is a reference only. Group pages always show candidate FBX.
const assembly=meta.assembly;
const placed=assembly?.members||[];
const from=placed.find(p=>p.model===query.get('from'))?.model||placed[0]?.model;
let marker,activeJoin=-1;
function selected(){
  return assembly?placed[Number(el('member').value)]:null;
}
function memberLabel(){
  const loc=selected();
  if(!assembly)return;
  const v=loc?.positions[Number(State.level)];
  el('placementInfo').textContent=loc
    ?'绕 Y 轴 '+loc.yaw*90+'°，平移 '+v.map(x=>+x.toFixed(6)).join(' / ')+' 米。上方数字仍为整组面数。'
    :'整组 '+placed.length+' 件'+(new Set(placed.map(x=>x.model)).size<placed.length?'，包含重复安放':'')+'。选择一件可单独查看。';
  el('spot').hidden=!assembly.marks.length||State.level!=='0';
}
function focus(centerPoint,extent){
  const dir=camera.position.clone().sub(controls.target).normalize();
  controls.target.copy(centerPoint);
  camera.position.copy(centerPoint).addScaledVector(dir,span*2);
  camera.zoom=T.MathUtils.clamp(span/Math.max(.01,extent),1,120);
  camera.updateProjectionMatrix();
  controls.update();
  render();
}
function hideMark(){
  if(marker){
    scene.remove(marker);
    marker.geometry.dispose();
    marker.material.dispose();
    marker=null;
  }
  if(assembly){
    el('residual').value='-1';
    el('residualInfo').textContent='1 毫米以上的原场景顶点偏差。选点可放大对照，橙点会透视显示。';
  }
}
function markPoint(){
  const rec=assembly.marks[Number(el('residual').value)];
  hideMark();
  if(!rec||!meshRoot){jump('default');return;}
  el('member').value='-1';
  el('residual').value=String(assembly.marks.indexOf(rec));
  applyMode();
  const point=new T.Vector3().fromArray(rec.point);
  const geometry=new T.BufferGeometry().setFromPoints([point]);
  marker=new T.Points(geometry,new T.PointsMaterial({size:10,color:0xea5e15,depthTest:false,depthWrite:false,transparent:true}));
  marker.renderOrder=125;
  scene.add(marker);
  el('residualInfo').textContent=rec.model+' · 原场景点到输入表面 '+rec.original+' 毫米，到候选表面 '+rec.mm+' 毫米。距离为单向测量，不能据此判定有缝隙。';
  if(assembly.context){
    const c=assembly.context;
    el('residualInfo').textContent+=c.check.front_support
      ?' 同位置的窗面沿法线偏移约 36.5 毫米。窗后 '+number(c.check.front_support.hits)+' 条射线均在 4.01 毫米内命中。'
      :' 这组点到邻栋 '+c.target+' 的最大距离为 '+(1000*c.check.max_gap_m).toFixed(4)+' 毫米。';
  }
  focus(point,2.7);
}
function seamLabel(){
  const tier=assembly?.joins?.[Number(State.level)];
  if(!tier)return;
  const menu=el('joint');
  el('joins').hidden=false;
  el('joinInfo').textContent=tier.names.length
    ? '独立件原位组合有 '+number(tier.before)+' 个冲突采样，拼装修订有 '+tier.after+' 个。仅限整组原位使用，单独摆放请用独立件。'
    : '该档位没有检出跨楼冲突，两个版本使用同一组模型。';
  menu.hidden=!tier.samples.length;
  el('jointDetails').hidden=!tier.samples.length;
  menu.replaceChildren(new Option('定位接缝 · '+tier.samples.length+' 处','-1'));
  tier.samples.forEach((rec,i)=>menu.add(new Option(rec.models.join(' / '),String(i))));
  menu.value=String(activeJoin);
  el('jointDetails').textContent='选择接缝后可切换版本对照。蓝点为原位组合的命中位置。';
}
function viewSeam(reframe){
  const sample=assembly?.joins?.[Number(State.level)]?.samples[activeJoin];
  if(!sample||!meshRoot)return;
  el('joint').value=String(activeJoin);
  const point=new T.Vector3().fromArray(sample.point);
  const geometry=new T.BufferGeometry().setFromPoints([point]);
  marker=new T.Points(geometry,new T.PointsMaterial({size:8,color:0x2076db,depthTest:false,depthWrite:false,transparent:true}));
  marker.renderOrder=125;
  scene.add(marker);
  const xyz=sample.point.map(x=>x.toFixed(3)).join(' / ');
  el('jointDetails').textContent=sample.models.join(' / ')+' · 原冲突点 X / Y / Z 为 '+xyz+' 米，观察方位 '+sample.azimuth+'°，仰角 '+sample.elevation+'°。切换版本可保留镜头。';
  if(reframe){
    const dir=directionFromAngles(sample.azimuth,sample.elevation);
    camera.position.copy(controls.target).addScaledVector(dir,span*2);
    focus(point,3.7);
  }else render();
}
function selectSeam(){
  if(!meshRoot)return;
  activeJoin=Number(el('joint').value);
  el('member').value='-1';
  hideMark();
  clearPick();
  applyMode();
  seamLabel();
  if(activeJoin>=0)viewSeam(true);
  else jump('default');
}
function setupAssembly(){
  if(!assembly)return;
  el('placements').hidden=false;
  el('source').hidden=!assembly.joins;
  if(assembly.joins){
    const [original,revised]=el('source').querySelectorAll('button');
    original.textContent='独立件';
    revised.value='q';
    revised.textContent='拼装修订';
    el('joint').addEventListener('change',selectSeam);
    seamLabel();
  }
  const select=el('member');
  select.add(new Option('整组查看','-1'));
  placed.forEach((p,i)=>select.add(new Option(p.label,i)));
  el('residual').add(new Option('查看 '+assembly.marks.length+' 个偏差点','-1'));
  assembly.marks.forEach((r,i)=>el('residual').add(new Option('点 '+r.index+' · '+r.mm+' 毫米',i)));
  memberLabel();
  hideMark();
  select.addEventListener('change',()=>{
    if(!renderer)return;
    activeJoin=-1;
    routeMenu.value='';removeRoute();
    hideMark();
    seamLabel();
    applyMode();
    if(!selected()){jump('default');return;}
    const node=meshRoot?.children.find(o=>o.userData.instance===selected().label);
    if(!node)return;
    const box=new T.Box3().setFromObject(node);
    focus(box.getCenter(new T.Vector3()),box.getSize(new T.Vector3()).length());
  });
  el('residual').addEventListener('change',markPoint);
}

function decode(name){
  const text=el('chunk-'+name).textContent;
  if(Uint8Array.fromBase64)return Uint8Array.fromBase64(text);
  const chars=atob(text);
  const data=new Uint8Array(chars.length);
  for(let i=0;i<chars.length;i++)data[i]=chars.charCodeAt(i);
  return data;
}
async function check(bytes,expected){
  if(!globalThis.crypto?.subtle)throw new Error('当前浏览器无法校验本地文件');
  const result=await crypto.subtle.digest('SHA-256',bytes);
  const id=Array.from(new Uint8Array(result),x=>x.toString(16).padStart(2,'0')).join('');
  if(id!==expected)throw new Error('预览数据的校验值不匹配');
}
function render(){
  if(renderer)renderer.render(scene,camera);
}
function sizeViewport(){
  const parent=el('viewport');
  const w=parent.clientWidth,h=parent.clientHeight;
  if(!w||!h)return;
  const scale=.605*span;
  const x=scale*Math.max(1,w/h),y=scale*Math.max(1,h/w);
  Object.assign(camera,{left:-x,right:x,top:y,bottom:-y});
  camera.updateProjectionMatrix();
  renderer.setSize(w,h,false);
  render();
}
function jump(name){
  if(!controls)return;
  const positions={default:[-1.05,.83,1.25],top:[0,1,.0001],bottom:[0,-1,.0001],underside:[.82,-.62,1.05],z:[0,0,1],'-z':[0,0,-1],x:[1,0,0],'-x':[-1,0,0]};
  const direction=name==='outline'?directionFromAngles(Number(outline.az),Number(outline.el)):
    new T.Vector3(...positions[name]).normalize();
  camera.position.copy(center).addScaledVector(direction,span*2);
  camera.zoom=1;
  camera.updateProjectionMatrix();
  controls.target.copy(center);
  controls.update();
  render();
}
function resetOutline(){
  if(!renderer||!outline)return;
  el('showCuts').checked=false;
  gradeMenu.value='off';
  rememberLines(new URL(location.href));
  syncLines();
  el('showBody').checked=true;
  el('showParts').checked=outline.scope==='whole';
  State.style='base';
  jump('outline');
  applyMode();
}
function initialize(){
  renderer=new T.WebGLRenderer({canvas:dom,antialias:true,alpha:true,powerPreference:'low-power'});
  renderer.setPixelRatio(Math.min(1.75,window.devicePixelRatio||1));
  renderer.outputColorSpace=T.SRGBColorSpace;
  scene=new T.Scene();
  camera=new T.OrthographicCamera(-1,1,1,-1,.001,span*8);
  controls=new OrbitControls(camera,dom);
  controls.minZoom=.35;
  controls.maxZoom=120;
  controls.zoomToCursor=true;
  controls.screenSpacePanning=true;
  controls.addEventListener('change',render);
  scene.add(new T.HemisphereLight(0xf7fbff,0xe4d7c2,1.68));
  const sun=new T.DirectionalLight(0xfff4dd,1.95);
  sun.position.set(-5,9,6);
  const rim=new T.DirectionalLight(0xe0ebff,.94);
  rim.position.set(4,4,-6);
  scene.add(sun,rim);
  const extent=Math.max(Math.abs(lo.x),Math.abs(hi.x),Math.abs(lo.z),Math.abs(hi.z));
  const cells=Math.max(4,2*Math.ceil(extent/8)+4);
  grid=new T.GridHelper(cells*8,cells,0x356b65,0x6a827e);
  grid.material.transparent=true;
  grid.material.opacity=.32;
  grid.material.depthWrite=false;
  grid.position.y=-.012;
  grid.renderOrder=1;
  scene.add(grid);
  if(meta.oculus){
    el('chapelEntry').hidden=false;
    el('focusEntry').addEventListener('click',()=>{
      el('showCuts').checked=false;
      gradeMenu.value='off';
      el('showBody').checked=true;
      el('showParts').checked=true;
      State.style='base';
      clearSight();
      rememberLines(new URL(location.href));
      syncLines();
      applyMode();
      jump('z');
      focus(new T.Vector3().fromArray(meta.oculus.target),6.3);
      dom.focus({preventScroll:true});
      el('viewport').scrollIntoView({block:'nearest'});
    });
  }
  if(outline){
    el('outlineView').hidden=false;
    el('outlineGuide').textContent=(outline.scope==='body'?'仅主体':'含子网格')+' · 方位 '+outline.az+'°，仰角 '+outline.el+'°。切换档位可对照近景。';
    el('outlineReset').addEventListener('click',resetOutline);
    resetOutline();
  }else jump(gradeMenu.value!=='off'?'underside':'default');
  observer=new ResizeObserver(sizeViewport);
  observer.observe(el('viewport'));
  sizeViewport();
  dom.addEventListener('webglcontextlost',()=>fail('图形上下文已中断，请刷新页面'));
}
function zoom(factor){
  camera.zoom=T.MathUtils.clamp(camera.zoom*factor,.35,120);
  camera.updateProjectionMatrix();
  render();
}
function modeBar(id,selected){
  for(const button of el(id).querySelectorAll('button'))button.setAttribute('aria-pressed',String(button.value===selected));
}
function counts(){
  const item=stage();
  const source=assembly?.joins?(State.src==='q'?'拼装修订':'独立件组合'):(State.src==='b'?'原始输入':'修订候选');
  seamLabel();
  modeBar('level',State.level);
  modeBar('source',State.src);
  modeBar('style',State.style);
  el('body').textContent=number(item.meshes.find(m=>m.kind==='Body').triangles);
  el('total').textContent=number(item.meshes.reduce((n,m)=>n+m.triangles,0));
  el('stage').textContent=source+' · '+stages[State.level]+' · 米制坐标';
  const path=new URLSearchParams({id:assembly?meta.project+'/'+from:meta.id});
  if(State.src==='b')path.set('source','1');
  el('back').href='../../index.html#'+path.toString();
  el('group').textContent=meta.group;
  el('texture').textContent=assembly?'各件按配置引用贴图。窗面复核沿用单件的检测结果，未计相邻楼栋遮挡。':'基础色 '+item.side.join(' × ')+' 像素。'+(item.previewNormals?' 原始输入有 '+item.previewNormals+' 个异常角点，预览时按面法线显示。':'');
  el('legend').replaceChildren();
  const subs=item.meshes.filter(m=>m.kind!=='Body');
  if(!subs.length)el('legend').textContent='本档仅含主体。';
  for(const row of subs){
    const span=document.createElement('span');
    const swatch=document.createElement('i');
    swatch.className='kind-'+row.kind;
    span.append(swatch,labels[row.kind]+' · '+number(row.triangles)+' 个三角形');
    el('legend').append(span);
  }
  const allowed=State.src!=='b'&&subs.some(row=>row.kind==='Win');
  el('style').querySelector('[value="risk"]').disabled=!allowed||!renderer;
  if(!allowed&&State.style==='risk')State.style='base';
  const url=new URL(location.href);
  url.hash=new URLSearchParams(assembly?{from,lod:State.level,...(State.src==='q'?{assembly:'1'}:{})}:{source:State.src==='b'?'1':'0',lod:State.level,...(outline||{})});
  rememberLines(url);
}
function fail(message){
  if(assembly?.joins&&State.src==='q'){
    message+='。静态图仅展示独立件组合。';
    el('stage').textContent='独立件组合 · '+stages[State.level]+' · 静态图';
  }
  el('busy').textContent=message;
  el('busy').hidden=false;
  el('busy').classList.add('notice');
  dom.hidden=true;
  el('fallback').src=assembly?'../../assemblies/Group-'+meta.asset+'-'+State.level+'A.webp':'../../'+(State.src==='a'?'previews/':'originals/')+meta.project+'/'+meta.asset+'-'+State.level+'A.webp';
  el('fallback').hidden=false;
  el('member').disabled=el('residual').disabled=el('joint').disabled=true;
  if(!renderer){
    for(const id of ['style','views','lens'])for(const b of el(id).querySelectorAll('button'))b.disabled=true;
    for(const name of ['showBody','showParts','showGrid'])el(name).disabled=true;
    el('hint').textContent='当前显示相同档位的静态投影。';
  }
}
function clearPick(){
  if(pickOutline){
    scene.remove(pickOutline);
    pickOutline.geometry.dispose();
    pickOutline.material.dispose();
    pickOutline=null;
  }
  el('face').textContent='单击可见表面，查看三角形编号、坐标与 UV。';
}
function dispose(root){
  if(!root)return;
  root.traverse(o=>{
    if(!o.isMesh)return;
    o.geometry.dispose();
    if(o.material.map){
      o.material.map.image?.close?.();
      o.material.map.dispose();
    }
    o.material.dispose();
  });
}
// Candidate geometry only. Exposure and line tests are separate and can be compared.
let lineOverlay,activeCut;
el('showCuts').checked=!assembly&&query.get('cuts')==='1';
function clearLine(name){
  if(!name)return;
  scene.remove(name);
  name.geometry.dispose();
  name.material.dispose();
}
function releaseLines(){
  clearLine(lineOverlay);
  clearLine(activeCut);
  lineOverlay=activeCut=null;
  el('cutPoint').textContent='';
  el('cutStudy').hidden=true;
}
function drawLines(rows,color,order){
  const pos=new Float32Array(rows.length*6);
  rows.forEach((row,i)=>{
    for(let j=0;j<6;j++)pos[6*i+j]=row[3+j]/10000;
  });
  const geometry=new T.BufferGeometry();
  geometry.setAttribute('position',new T.BufferAttribute(pos,3));
  const line=new T.LineSegments(geometry,new T.LineBasicMaterial({color,depthTest:false,depthWrite:false,transparent:true}));
  line.renderOrder=order;
  scene.add(line);
  return line;
}
function rememberLines(url){
  const hash=new URLSearchParams(url.hash.slice(1));
  if(State.style==='risk')hash.set('sight','1');else hash.delete('sight');
  if(meta.crossings?.[key()]&&el('showCuts').checked)hash.set('cuts','1');
  else hash.delete('cuts');
  if(meta.ground?.[key()]&&gradeMenu.value!=='off')hash.set('grade',gradeMenu.value==='zero'?'1':gradeMenu.value);
  else hash.delete('grade');
  url.hash=hash;
  history.replaceState(null,'',url);
}
function syncLines(){
  const active=el('showCuts').checked;
  if(lineOverlay)lineOverlay.visible=active;
  if(activeCut)activeCut.visible=active;
  el('cutPoint').hidden=!active;
  if(meta.crossings?.[key()])rememberLines(new URL(location.href));
  render();
}
function selectLine(){
  clearLine(activeCut);
  activeCut=null;
  el('cutPoint').textContent='';
  const row=meta.crossings?.[key()]?.lines[Number(el('cutLocation').value)];
  if(!row){jump('default');return;}
  el('showCuts').checked=true;
  activeCut=drawLines([row],0xe35523,123);
  const point=new T.Vector3().fromArray(row,3).add(new T.Vector3().fromArray(row,6)).multiplyScalar(.00005);
  el('cutPoint').textContent='橙色交线 · 主体三角形 '+number(row[0]+1)+'，窗面三角形 '+number(row[1]+1)+
    '。中点坐标（米） '+point.toArray().map(x=>x.toFixed(4)).join('，')+'。';
  syncLines();
  focus(point,Math.max(1.2,row[2]*2.8));
}
function addLines(){
  const block=meta.crossings?.[key()];
  if(!block)return;
  const menu=el('cutLocation');
  menu.replaceChildren();
  menu.add(new Option('全部显示 · 选择交线放大','-1'));
  el('cutStudy').hidden=false;
  el('cutToggle').hidden=menu.hidden=!block.count;
  const draw=block.count>block.lines.length?'只画最长的 '+number(block.lines.length)+' 条。':'';
  el('cutInfo').textContent='有 '+number(block.count)+' 对三角形相交，涉及 '+number(block.faces)+' 个窗面三角形。'+draw+
    '只计双向穿过平面且交线均超过 1 毫米的情况。未剔除透明区域，可能包含窗框或窗台。';
  if(!block.count)return;
  lineOverlay=drawLines(block.lines,0x1662de,115);
  block.lines.forEach(([i,j,d],at)=>menu.add(new Option('第 '+(at+1)+' 条 · '+number(+(d*1000).toFixed(1))+' 毫米',at)));
  syncLines();
}
el('showCuts').addEventListener('change',syncLines);
el('cutLocation').addEventListener('change',selectLine);

// Boxes follow the authored ramps, even when the source mesh or rail is sloped.
const routeMenu=el('deckPath');
const routeLayers=[];
const routeNames={deck:'主桥面',return:'折返',rise:'错层',upper:'上层',lower:'下层',corner:'转角',spur:'支路'};
function removeRoute(){
  while(routeLayers.length)clearLine(routeLayers.pop());
  el('deckReading').textContent='';
}
function addSegments(points,color,order,layers=routeLayers){
  if(!points.length)return;
  const geometry=new T.BufferGeometry().setFromPoints(points);
  const material=new T.LineBasicMaterial({color,depthTest:false,depthWrite:false,transparent:true});
  const line=new T.LineSegments(geometry,material);
  line.renderOrder=order;
  scene.add(line);
  layers.push(line);
}
function showRoute(reframe=false){
  if(!assembly?.paths)return;
  removeRoute();
  const runs=assembly.paths[['Main','_LOD1','_LOD2'][Number(State.level)]];
  const previous=routeMenu.value;
  routeMenu.replaceChildren(new Option('选择桥面区段',''),new Option('查看全部测量范围','all'));
  const entries=new Map();
  for(const [route,segments] of Object.entries(runs)){
    segments.forEach((item,i)=>{
      const id=route+'/'+i;
      const name=routeNames[route]+(segments.length>1?' '+(i+1):'');
      entries.set(id,item);
      routeMenu.add(new Option(name+' · '+item.length.toFixed(1)+' 米',id));
      item.gaps.forEach((_,j)=>routeMenu.add(new Option(name+' · 端部细缝 '+(j+1),id+'/'+j)));
    });
  }
  if([...routeMenu.options].some(o=>o.value===previous))routeMenu.value=previous;
  el('deckPanel').hidden=false;
  if(!routeMenu.value||!meshRoot){
    if(reframe)jump('default');
    return;
  }
  const [part,num,gap]=routeMenu.value.split('/');
  const segment=entries.get(part+'/'+num);
  const runsShown=segment?[segment]:[...entries.values()];
  const lines=[],marks=[];
  const vec=p=>new T.Vector3().fromArray(p);
  const up=new T.Vector3(0,2,0);
  let target,extent;
  for(const s of runsShown){
    const a=vec(s.start),b=vec(s.end);
    const along=b.clone().sub(a).setY(0).normalize();
    const cross=new T.Vector3(-along.z,0,along.x);
    if(s.pads[0])a.addScaledVector(along,-.75);
    if(s.pads[1])b.addScaledVector(along,.75);
    const outline=[a.clone().addScaledVector(cross,-.75),a.clone().addScaledVector(cross,.75),
                   b.clone().addScaledVector(cross,.75),b.clone().addScaledVector(cross,-.75)];
    outline.forEach((p,i)=>{
      const q=outline[(i+1)%4];
      const top=p.clone().add(up);
      lines.push(p,q,top,q.clone().add(up),p,top);
    });
    if(s.ceiling&&gap===undefined){
      const high=vec(s.ceiling.point);
      marks.push(high,high.clone().addScaledVector(up,-s.ceiling.height/2));
    }
    s.gaps.forEach((pair,j)=>{
      if(gap!==undefined&&Number(gap)!==j)return;
      const start=vec(pair[0]),end=vec(pair[1]);
      const middle=start.clone().lerp(end,.5);
      if(gap!==undefined){target=middle;extent=2.15;}
      marks.push(start,end);
      if(s.backing)marks.push(middle,middle.clone().addScaledVector(up,-s.backing/2));
    });
  }
  addSegments(lines,0x008c91,112);
  addSegments(marks,0xf16012,120);
  let reading='共 '+runsShown.length+' 段。青色线框为测量范围，橙线表示上方最近表面或桥面细缝。';
  if(segment){
    const s=segment;
    const side=s.sides.map(v=>v==null?'无命中':v.toFixed(2)+' 米').join(' / ');
    reading='标高 '+s.start[1].toFixed(2)+' → '+s.end[1].toFixed(2)+' 米，坡度 '+(s.grade*100).toFixed(1)+'%。'+
      (s.ceiling?'上方最小竖向距离 '+s.ceiling.height.toFixed(3)+' 米。':'上方未命中其他表面。')+
      '中心线到两侧构件 '+side+'。';
    if(s.gaps.length)reading+='面层有 '+s.gaps.length+' 处空隙。'+(s.backing?'下方 '+(s.backing*100).toFixed(0)+' 厘米有连续板面。':'需复查下方构件。');
    if(gap!==undefined)reading+='所选细缝中点（米） '+target.toArray().map(n=>n.toFixed(3)).join(' / ')+'。';
    if(s.blocked)reading+='测量范围内存在遮挡。';
  }
  el('deckReading').textContent=reading;
  if(reframe){
    if(segment)focus(target??vec(segment.start).lerp(vec(segment.end),.5),extent??Math.max(3.5,segment.length*1.2));
    else jump('default');
  }
  render();
}
routeMenu.addEventListener('change',()=>{
  if(!renderer||!meshRoot||!assembly?.paths)return;
  el('member').value='-1';
  applyMode();
  showRoute(true);
});

// Local slope references intersect the model origin. They never alter mesh positions.
const gradeMenu=el('gradeMode');
const gradeLayers=[];
const slopes={off:[0,0],zero:[0,0],xp:[.05,0],xn:[-.05,0],zp:[0,.05],zn:[0,-.05]};
if(!assembly&&!outline&&meta.ground?.a0){
  const choice=query.get('grade');
  if(choice==='1')gradeMenu.value='zero';
  else if(Object.hasOwn(slopes,choice))gradeMenu.value=choice;
}
function resetGrade(){
  while(gradeLayers.length)clearLine(gradeLayers.pop());
  el('gradePanel').hidden=true;
}
function addGrade(){
  const g=meta.ground?.[key()];
  if(!g||assembly)return;
  const body=materialModes.find(m=>m.kind==='Body')?.mesh;
  if(!body||body.userData.fbx_sha256!==g.body)throw new Error('底面记录与主体不符');
  paintFaces(body,g.down,0xe99237,84,gradeLayers,.68);
  const points=[];
  for(const [x,z,a,b] of g.lines)points.push(new T.Vector3(x/1e4,0,z/1e4),new T.Vector3(a/1e4,0,b/1e4));
  addSegments(points,0x00858a,85,gradeLayers);
  el('gradePanel').hidden=false;
  const amount=n=>n.toLocaleString('zh-CN',{maximumFractionDigits:3});
  let text='零标高朝下 '+number(g.down.length)+' 面，合并投影 '+amount(g.area)+' ㎡。另有 '+number(g.crossing)+' 面穿越零标高。';
  if(State.level!=='0')text+='相对近景少覆盖 '+amount(g.vsMain[0])+' ㎡，多覆盖 '+amount(g.vsMain[1])+' ㎡。';
  if(State.src==='a'&&g.vsInput.some(x=>x>.0005))text+='相对原件同档少覆盖 '+amount(g.vsInput[0])+' ㎡，多覆盖 '+amount(g.vsInput[1])+' ㎡。';
  if(g.wideDown!==g.down.length)text+='将 0.01 毫米容差放宽到 0.1 毫米时，朝下投影为 '+amount(g.wideArea)+' ㎡。';
  if(!g.bounds)text+='最低点相对零标高 '+(g.height[0]*1000).toFixed(4)+' 毫米。';
  el('gradeInfo').textContent=text;
}
function syncGrade(){
  const g=meta.ground?.[key()];
  if(!g||assembly||el('gradePanel').hidden)return;
  const active=gradeMenu.value!=='off', [gx,gz]=slopes[gradeMenu.value];
  grid.matrixAutoUpdate=false;
  grid.matrix.set(1,0,0,0, gx,1,gz,active?0:-.012, 0,0,1,0, 0,0,0,1);
  grid.matrixWorldNeedsUpdate=true;
  grid.material.opacity=active ? .65 : .32;
  for(const layer of gradeLayers)layer.visible=active&&el('showBody').checked;
  const out=el('gradeReading');
  out.hidden=!active;
  let desc='橙色为朝下底面，青线为零标高截线。两者透视显示。';
  if(!g.bounds)desc='在 0.01 毫米容差下没有零标高接点。';
  if(!el('showBody').checked)desc='勾选主体可显示底面和截线。';
  if(gx||gz){
    desc+='参考网格穿过原点。';
    if(g.bounds){
      const [x1,x2,z1,z2]=g.bounds;
      const range=[gx*x1+gz*z1,gx*x2+gz*z2].sort((a,b)=>a-b);
      desc+='在接地范围内，坡面标高从 '+range[0].toFixed(3)+' 到 '+range[1].toFixed(3)+' 米。';
    }
  }
  if(!el('showGrid').checked)desc+='已隐藏参考网格。';
  out.textContent=desc+' 此处不模拟游戏地形和自动地基。';
}
function gradeChange(){
  if(!renderer)return;
  if(gradeMenu.value!=='off'){
    el('showBody').checked=true;
    el('showGrid').checked=true;
  }
  rememberLines(new URL(location.href));
  applyMode();
}
gradeMenu.addEventListener('change',gradeChange);
el('gradeBottom').addEventListener('click',()=>{
  if(gradeMenu.value==='off')gradeMenu.value='zero';
  gradeChange();
  jump('bottom');
});

const sightLayers=[];
function clearSight(){
  for(const layer of sightLayers)clearLine(layer);
  sightLayers.length=0;
  el('sightText').textContent='';
  el('sightFace').value='';
}
function addSight(){
  const proof=meta.sightlines?.[key()];
  const menu=el('sightFace');
  el('sightPanel').hidden=!proof;
  if(!proof)return;
  const n=proof.rays.length,hidden=stage().hidden.length;
  const inside=new Set(proof.inside.map(row=>row[0]));
  el('sightInfo').textContent='共 '+number(n)+' 个三角形，'+number(n-hidden)+' 个找到通向外部的视线。'+
    (hidden?'尚未确认 '+number(hidden)+' 个，共 '+Number(proof.unresolved.toFixed(5))+' 平方米。':'')+
    (inside.size?'其中 '+number(inside.size)+' 个位于闭合实体内部。':'')+
    ' 未计玻璃、相邻建筑和地形，主体两面均挡光。';
  menu.replaceChildren(new Option('定位待核对窗面 · 按面积排列',''));
  for(const [id,a]of proof.largest){
    menu.add(new Option((inside.has(id)?'实体内 · ':'')+'第 '+number(id+1)+' 面 · '+Number(a.toPrecision(5))+' ㎡',String(id)));
  }
  if(hidden>proof.largest.length){
    menu.options[0].text='最大 '+proof.largest.length+' 片 · 其余可输入编号';
  }
  menu.hidden=!hidden;
  el('sightNumber').max=n;
  el('sightNumber').value=1;
}
function windowStudy(){
  const proof=meta.sightlines?.[key()],field=el('sightNumber');
  if(!proof||!renderer)return;
  if(!field.value||!field.checkValidity()){
    el('sightText').textContent='请输入 1 至 '+number(proof.rays.length)+' 之间的整数。';
    return;
  }
  const id=Number(field.value)-1;
  const item=materialModes.find(v=>v.kind==='Win');
  if(!item)return;
  const mesh=item.mesh,g=mesh.geometry;
  const pts=[0,1,2].map(k=>new T.Vector3().fromBufferAttribute(g.getAttribute('position'),g.index.getX(3*id+k)).applyMatrix4(mesh.matrixWorld));
  const triangle=new T.Triangle(...pts);
  const normal=triangle.getNormal(new T.Vector3());
  const code=proof.rays[id],origin=triangle.getMidpoint(new T.Vector3());
  const aim=normal.clone(),grid=meta.sightGrid;
  let label='第 '+number(id+1)+' 面。';
  clearSight();
  if(normal.lengthSq()<.9){
    el('sightText').textContent=label+'单精度三角形过小，需在原 FBX 查看。';
    return;
  }
  if(code){
    const weights=grid.samples[(code-1)%grid.samples.length];
    const [az,elv]=grid.directions[Math.floor((code-1)/grid.samples.length)];
    origin.set(0,0,0);
    pts.forEach((p,i)=>origin.addScaledVector(p,weights[i]));
    const up=Math.abs(normal.y)>.95?new T.Vector3(0,0,-1):new T.Vector3(0,1,0);
    const right=up.cross(normal).normalize(),vertical=normal.clone().cross(right);
    const a=T.MathUtils.degToRad(az),h=T.MathUtils.degToRad(elv);
    aim.multiplyScalar(Math.cos(a)).addScaledVector(right,Math.sin(a)).multiplyScalar(Math.cos(h)).addScaledVector(vertical,Math.sin(h));
    label+='沿已验证的视线观察。相对法线左右偏转 '+az+'°，局部仰角 '+elv+'°。旋转可见青色射线。方向按预览网格近似绘制。';
    addSegments([origin,origin.clone().addScaledVector(aim,span)],0x04c4dc,126,sightLayers);
  }else{
    const wall=proof.inside.find(row=>row[0]===id);
    label+=wall?'三角形位于封闭实体内部，最小净距约 '+Number((wall[3]*1000).toFixed(3))+' 毫米。':'抽样未找到畅通视线，需要在游戏内核对。';
    label+='当前沿窗面法线观察，黄色轮廓可透视。';
  }
  addSegments([pts[0],pts[1],pts[1],pts[2],pts[2],pts[0]],0xffcc18,125,sightLayers);
  State.style='risk';
  el('showParts').checked=true;
  if(proof.largest.some(([i])=>i===id))el('sightFace').value=String(id);
  el('sightText').textContent=label;
  camera.position.copy(controls.target).addScaledVector(aim,2*span);
  focus(origin,Math.max(.02,...pts.map(p=>p.distanceTo(origin)))*3);
  applyMode();
  rememberLines(new URL(location.href));
}
el('sightFace').addEventListener('change',()=>{
  if(el('sightFace').value===''){clearSight();render();return;}
  el('sightNumber').value=Number(el('sightFace').value)+1;
  windowStudy();
});
el('sightView').addEventListener('click',windowStudy);
el('sightNumber').addEventListener('keydown',e=>{if(e.key==='Enter')windowStudy();});
el('sightReset').addEventListener('click',()=>{clearSight();jump('default');});
function resetModel(){
  clearSight();
  el('sightPanel').hidden=true;
  resetGrade();
  removeRoute();
  el('deckPanel').hidden=true;
  releaseLines();
  clearPick();
  hideMark();
  for(const row of materialModes){
    row.mesh.material=row.base;
    row.normal.dispose();
    row.wire.dispose();
  }
  materialModes=[];
  for(const h of highlights){scene.remove(h);dispose(h);}
  highlights=[];
  if(meshRoot){scene.remove(meshRoot);dispose(meshRoot);meshRoot=null;}
}
function paintFaces(mesh,ids,color,order,layers=highlights,opacity=.9){
  if(!ids.length)return;
  const g=mesh.geometry,positions=g.getAttribute('position');
  const coords=new Float32Array(ids.length*9);
  const v=new T.Vector3();
  for(let i=0;i<ids.length;i++)for(let j=0;j<3;j++){
    const ix=g.index.getX(ids[i]*3+j);
    v.fromBufferAttribute(positions,ix).applyMatrix4(mesh.matrixWorld).toArray(coords,i*9+j*3);
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.BufferAttribute(coords,3));
  const h=new T.Mesh(geo,new T.MeshBasicMaterial({color,side:T.DoubleSide,depthTest:false,depthWrite:false,transparent:true,opacity}));
  h.renderOrder=order;
  h.userData.instance=mesh.userData.instance;
  layers.push(h);
  scene.add(h);
}
function applyMode(){
  if(!renderer)return;
  const risk=State.style==='risk';
  memberLabel();
  const frame=selected()?stage().sources[selected().model]:stage();
  const showParts=el('showParts').checked;
  modeBar('style',State.style);
  el('hint').textContent={
    base:'主体使用基础色贴图，窗面和玻璃按类别着色。',
    normal:'颜色表示朝向，旋转视图可观察折角与法线变化。',
    wire:'按实际三角形绘制线框，可分别隐藏主体和子网格。',
    risk:'橙色标出在近距离斜向测试中未见的窗面（'+number(frame.localCount??frame.local.length)+' 片）。红色标出在通向外部的抽样视线中未能确认可见的窗面（'+number(frame.hiddenCount??frame.hidden.length)+' 片）。两项可重合，均会透视显示。'
  }[State.style];
  if(risk&&!showParts)el('hint').textContent='勾选子网格可显示遮挡抽样结果。';
  for(const row of materialModes){
    row.mesh.visible=(!selected()||selected().label===row.mesh.userData.instance)&&(row.kind==='Body'?el('showBody').checked:showParts);
    row.mesh.material=risk?row.base:row[State.style];
  }
  for(const h of highlights)h.visible=risk&&showParts&&(!selected()||selected().label===h.userData.instance);
  if(!risk||!showParts)clearSight();
  grid.visible=el('showGrid').checked;
  syncGrade();
  clearPick();
  render();
}
function insert(root,desc,place){
  meshRoot.add(root);
  root.updateMatrixWorld(true);
  const expected=new Map(desc.meshes.map(s=>[s.kind,s]));
  root.traverse(o=>{
    if(!o.isMesh)return;
    const kind=o.material.name,info=expected.get(kind);
    if(!info||o.geometry.index?.count!==info.triangles*3||o.userData.fbx_sha256!==info.sha256)
      throw new Error('三维数据与模型记录不一致');
    expected.delete(kind);
    o.userData.kind=kind;
    o.userData.file=info.name;
    o.userData.instance=place?.label;
    o.userData.missing=desc.hidden;
    const base=o.material;
    if(kind!=='Body'){
      const mat=new T.MeshBasicMaterial({color:base.color,side:T.DoubleSide});
      if(kind==='Gls'){mat.transparent=true;mat.opacity=.42;mat.depthWrite=false;}
      base.dispose();
      o.material=mat;
    }
    materialModes.push({mesh:o,kind,base:o.material,normal:new T.MeshNormalMaterial(),
      wire:new T.MeshBasicMaterial({wireframe:true,color:kind==='Body'?0x3d595c:o.material.color})});
    if(kind==='Win'){
      const full=new Set(desc.hidden);
      paintFaces(o,desc.local.filter(x=>!full.has(x)),riskColors[0],100);
      paintFaces(o,desc.hidden,riskColors[1],101);
    }
  });
  if(expected.size)throw new Error('预览缺少网格');
}
async function loadModel(block,frame,tick){
  const packed=decode(block);
  const data=await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  if(data.byteLength!==frame.bytes)throw new Error('几何数据长度不一致');
  await check(data,frame.glb);
  if(tick!==generation)return;
  const png=decode(frame.texture);
  await check(png,frame.texture);
  if(tick!==generation)return;
  const address=URL.createObjectURL(new Blob([png],{type:'image/png'}));
  try{
    const manager=new T.LoadingManager();
    manager.setURLModifier(url=>{
      if(url!==frame.texture+'.png')throw new Error('预览拒绝未登记的贴图');
      return address;
    });
    return await new GLTFLoader(manager).parseAsync(data,'');
  }finally{URL.revokeObjectURL(address);}
}
async function show(){
  const tick=++generation;
  delete dom.dataset.ready;
  counts();
  if(!renderer){fail('此浏览器未启用 WebGL 2，已切换静态预览');return;}
  resetModel();
  el('fallback').hidden=true;
  dom.hidden=false;
  el('busy').classList.remove('notice');
  el('busy').hidden=false;
  el('busy').textContent='正在读取本地模型…';
  const tag=key(),frame=stage();
  el('member').disabled=el('residual').disabled=el('joint').disabled=true;
  try{
    await new Promise(r=>requestAnimationFrame(r));
    if(tick!==generation)return;
    meshRoot=new T.Group();
    scene.add(meshRoot);
    let count=0;
    for(const [name,desc] of Object.entries(frame.sources||{single:frame})){
      const model=await loadModel(desc.block||tag,desc,tick);
      if(tick!==generation){if(model)dispose(model.scene);return;}
      const targets=assembly?placed.filter(p=>p.model===name):[null];
      for(const [i,place] of targets.entries()){
        const root=i===targets.length-1?model.scene:model.scene.clone();
        if(place){
          root.rotation.y=place.yaw*Math.PI/2;
          root.position.fromArray(place.positions[Number(State.level)]);
          root.userData.instance=place.label;
        }
        insert(root,desc,place);
        count++;
      }
    }
    if(count!==(assembly?placed.length:1))throw new Error('组合实例数不符');
    const expected=frame.meshes.reduce((n,m)=>n+m.triangles,0);
    if(materialModes.reduce((sum,row)=>sum+row.mesh.geometry.index.count/3,0)!==expected)throw new Error('总面数不一致');
    addLines();
    addSight();
    addGrade();
    applyMode();
    showRoute();
    el('busy').hidden=true;
    el('member').disabled=el('residual').disabled=el('joint').disabled=false;
    dom.dataset.instances=String(count);
    if(activeJoin>=0)viewSeam(false);
    dom.dataset.ready=tag;
  }catch(error){
    if(tick!==generation)return;
    console.error(error);
    resetModel();
    fail('三维复核暂不可用，已切换静态预览。'+error.message);
  }
}
function inspect(evt){
  if(!meshRoot||!dragStart||evt.button!==0||Math.hypot(evt.clientX-dragStart.x,evt.clientY-dragStart.y)>4)return;
  dragStart=null;
  const size=dom.getBoundingClientRect();
  const pos=new T.Vector2(2*(evt.clientX-size.left)/size.width-1,1-2*(evt.clientY-size.top)/size.height);
  const ray=new T.Raycaster();
  ray.setFromCamera(pos,camera);
  const list=materialModes.map(x=>x.mesh).filter(o=>o.visible);
  const hit=ray.intersectObjects(list,false)[0];
  clearPick();
  if(!hit){render();return;}
  const o=hit.object,g=o.geometry,uv=hit.uv;
  const fix=a=>(+a.toFixed(5)).toString();
  const lines=[o.userData.file+'.fbx','三角形 '+number(hit.faceIndex+1)+' / '+number(g.index.count/3),
    'X / Y / Z　'+hit.point.toArray().map(fix).join(' / ')+' 米'];
  if(o.userData.instance)lines.unshift('组合安放 · '+o.userData.instance);
  if(uv){
    lines.push('U / V　'+fix(uv.x)+' / '+fix(1-uv.y));
    if(o.userData.kind==='Win'){
      const cells=[Math.floor(uv.x*5)+1,Math.floor((1-uv.y)*5)+1];
      lines.push('房间格　第 '+cells[0]+' 列，第 '+cells[1]+' 行（从左下起）');
    }
  }
  if(State.src!=='b'&&o.userData.kind==='Win'){
    if(o.userData.missing.includes(hit.faceIndex))lines.push('待核对外部视线');
    if(meta.sightlines?.[key()]){
      clearSight();
      el('sightNumber').value=hit.faceIndex+1;
      lines.push('在「整栋视线」中查看所选编号。');
    }
  }
  el('face').textContent=lines.join('\n');
  const xyz=[hit.face.a,hit.face.b,hit.face.c].map(i=>new T.Vector3().fromBufferAttribute(g.getAttribute('position'),i).applyMatrix4(o.matrixWorld));
  pickOutline=new T.LineLoop(new T.BufferGeometry().setFromPoints(xyz),new T.LineBasicMaterial({color:0xd04e1b,depthTest:false,transparent:true}));
  pickOutline.renderOrder=120;
  scene.add(pickOutline);
  render();
}
function onButtons(id,fn){
  el(id).addEventListener('click',e=>{
    const b=e.target.closest('button');
    if(b&&!b.disabled)fn(b.value);
  });
}
onButtons('source',v=>{State.src=v;show();});
onButtons('level',v=>{activeJoin=-1;State.level=v;show();});
onButtons('style',v=>{State.style=v;applyMode();rememberLines(new URL(location.href));});
onButtons('views',jump);
onButtons('lens',v=>zoom(v==='in'?1.25:.8));
for(const id of ['showBody','showParts','showGrid'])el(id).addEventListener('change',applyMode);
dom.addEventListener('pointerdown',e=>{dragStart={x:e.clientX,y:e.clientY};});
dom.addEventListener('pointerup',inspect);
dom.addEventListener('keydown',e=>{
  if(!controls)return;
  const dir=camera.position.clone().sub(controls.target);
  const s=new T.Spherical().setFromVector3(dir);
  switch(e.key){
    case 'ArrowLeft':s.theta-=.15;break;
    case 'ArrowRight':s.theta+=.15;break;
    case 'ArrowUp':s.phi-=.15;break;
    case 'ArrowDown':s.phi+=.15;break;
    case '+':case '=':zoom(1.25);e.preventDefault();return;
    case '-':zoom(.8);e.preventDefault();return;
    case 'Home':jump('default');e.preventDefault();return;
    default:return;
  }
  e.preventDefault();
  s.makeSafe();
  camera.position.copy(controls.target).add(dir.setFromSpherical(s));
  controls.update();
  render();
});
setupAssembly();
try{initialize();}catch(error){console.warn(error);renderer=null;}
show();
