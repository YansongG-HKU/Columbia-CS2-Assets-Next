'use strict';
const $ = id => document.getElementById(id);
const record = JSON.parse($('data').textContent);
const models = record.models;
const number = n => Number(n).toLocaleString('en-US');
const stateNames = {review:'需修订',inspect:'需目检',checked:'离线已核'};
const titles = ['近景','中景','远景'];
const assemblyNotes={
  Woodlawn:'餐厅低矮，单栋端面会露出开口。请对照宿舍与餐厅组合检查连接处和屋顶草地。',
  WomensQuadrangle:'联排楼端部按相邻楼栋留口。应在组合状态检查屋脊、走廊和端墙。',
  Midway:'工作室与 Taft House 共用的邻接面保持开放。请同时查看两侧采光带。',
  Harper:'24 个偏差点在独立建筑外，但均距相邻 Wieboldt Hall 表面不到 0.006 毫米。打开三维组合查看位置。',
  CampusNorth:'4 个偏差点对应平移约 36.5 毫米的窗面轮廓。窗后 2,048 条射线均命中主体。请在三维组合中核对。',
  BlakeCobb:'按实尺寸接触研究摆放。地图代理稿曾单独缩放 Cobb，本页保留实尺寸。',
  IdaBurton:'原场景用于并排比较两座建筑，水平间距不能作为地理定位依据。',
  Ryerson:'Eckhart 独立模型保留封端，组合时检查墙面交叠。'
};
const fields = ['search','project','tag','status'];
const stats = (label,n,unit,warn=false) => {
  const node = make('div','','stat');
  node.dataset.warn = Number(warn);
  node.append(make('span',label),make('b',n),make('em',unit));
  $('stats').append(node);
};
function make(tag,content,cls='') {
  const node = document.createElement(tag);
  node.textContent=content;
  if(cls) node.className=cls;
  return node;
}
function option(label,value) {
  const node=make('option',label);
  node.value=value;
  return node;
}
function human(name) {
  return name.replace(/^NA_/,'').replace(/_(\d+x\d+)$/,' · $1').replace(/_/g,' ')
    .replace(/([a-z])([A-Z])/g,'$1 $2').replace(/([A-Z])([A-Z][a-z])/g,'$1 $2')
    .replace(/St Pauls Chapel Trial/,'St. Paul’s Chapel').replace(/DAngelo/,'D’Angelo');
}
function link(url,label){
  const node=make('a',label);
  node.href=url;
  return node;
}
function toggle(pair,index){
  pair.forEach((x,i)=>$(x).setAttribute('aria-pressed',String(index===i)));
}
function total(key) {
  return models.reduce((v,m)=>v+m[key].reduce((a,b)=>a+b,0),0);
}
function summary(){
  for(const row of record.omitted) {
    const msg=make('p',record.projects[row.p]+' · '+row.name+' 缺少 '+row.count+' 个原文件，整组已暂缓，未计入下方结果。');
    msg.append(' ',link('missing.csv','查看文件名和校验值'));
    $('omitted').append(msg);
  }
  const counts=Object.values(record.counts);
  const totalFBX=counts.reduce((v,c)=>v+c.fbx,0);
  const buildings=models.filter(m=>m.kind==='building');
  const missed=buildings.filter(m=>m.tags.includes('budget')).length;
  const before=total('before'),after=total('body');
  stats('候选记录',number(models.length),counts.length+' 个仓库 · '+number(totalFBX)+' 个 FBX');
  stats('三档主体三角形总计',number(after),'输入合计 '+number(before));
  stats('主体面数净变化',((after-before)/before*100).toFixed(1).replace('-','−')+'%','按独立文件计算');
  stats('主体超出建议的建筑',number(missed)+' / '+buildings.length,'只看中景和远景主体',missed>0);
  for(const key of ['totalMid','totalFar']){
    const matches=buildings.filter(m=>m.tags.includes(key));
    const button=$(key);
    button.querySelector('b').textContent=matches.length+' 组';
    button.disabled=!matches.length;
    button.onclick=()=>{
      for(const k of fields)$(k).value=k==='tag'?key:'';
      camera='A';prior=false;include=true;
      filter();select(null);
    };
  }
  for(const [p,v] of Object.entries(record.projects)) {
    $('project').append(option(v+' · '+record.counts[p].assets,p));
  }
}
let active=null;
let camera='A';
let prior=false;
let include=false;
let visible=[];
function filter(){
  const q=$('search').value.trim().toLowerCase().replace(/[\s_’'.-]/g,'');
  const project=$('project').value,tag=$('tag').value,status=$('status').value;
  visible=models.filter(m=>
    (!project||project===m.p) && (!tag||m.tags.includes(tag)) && (!status||m.status===status)
    && [m.asset,human(m.asset),m.dir,m.type,m.project].some(s=>s.toLowerCase().replace(/[\s_’'.-]/g,'').includes(q))
  );
  const sortedMid=tag==='totalMid',sortedFar=tag==='totalFar';
  if(sortedMid)visible.sort((a,b)=>b.all[1]/b.all[0]-a.all[1]/a.all[0]);
  if(sortedFar)visible.sort((a,b)=>b.all[2]-a.all[2]);
  $('orderNote').textContent=sortedMid?'中景占比从高到低':sortedFar?'远景面数从高到低':'按记录计数';
  $('matches').textContent=visible.length+' / '+models.length+' 条';
  const list=document.createDocumentFragment();
  const selector=document.createDocumentFragment();
  visible.forEach(m=>{
    const button=make('button','','asset');
    button.type='button';
    button.dataset.id=m.id;
    const meta=make('span','','meta');
    meta.append(make('span',m.project+' · '+m.type),make('span',stateNames[m.status],'status '+m.status));
    button.append(make('b',human(m.asset)),meta);
    button.addEventListener('click',()=>select(m.id));
    list.append(button);
    selector.append(option(human(m.asset)+' / '+m.project,m.id));
  });
  $('list').replaceChildren(list);
  $('mobile').replaceChildren(selector);
  $('mobile').disabled=!visible.length;
}
function url(mode){
  const p = new URLSearchParams();
  fields.forEach(k=>{if($(k).value)p.set(k,$(k).value);});
  if(active)p.set('id',active.id);
  if(camera==='B')p.set('view','B');
  if(prior)p.set('source','1');
  if(include)p.set('all','1');
  const href='#'+p.toString();
  if(href!==location.hash)history[mode+'State'](null,'',href);
}
function drawImages(){
  const orbit=$('orbit');
  orbit.hidden=!active.orbit;
  if(active.orbit)orbit.href=active.orbit+'#source='+(prior?'1':'0');
  else orbit.removeAttribute('href');
  toggle(['ca','cb'],camera==='B'?1:0);
  toggle(['revised','prior'],prior?1:0);
  const nodes=triptych(null);
  const assemblies=$('assemblies');
  const groups=Object.values(record.groups).filter(g=>g.project===active.p && Object.hasOwn(g.members,active.asset));
  const isBridge=active.p==='Skybridge';
  $('ensembleTitle').textContent=isBridge?'天桥与道具装配预览':'相邻建筑组合预览';
  const download=$('groupTable');
  download.href=isBridge?'Skybridge/attachments.csv':'placements.csv';
  download.textContent=isBridge?'下载 88 处道具位置':'下载各栋坐标';
  assemblies.hidden=groups.length===0;
  const content=$('ensemble');
  content.replaceChildren();
  for(const group of groups) {
    const item=make('section','','assembly');
    const name=make('h3',human(group.label)+' · '+(isBridge?group.attachments+' 处道具':Object.keys(group.members).length+' 栋'));
    const text=make('p',isBridge?'按仓库原始安放清单复核坐标和朝向。':group.common?'使用共同原点，沿用各栋模型的原始坐标。':'按原始 Blender 场景的顶点匹配结果推算旋转和平移。');
    if(!isBridge){
      if(assemblyNotes[group.label])text.append(' '+assemblyNotes[group.label]);
      if(!group.compatible)text.append(' 组合中有源场景顶点距候选表面达到或超过 1 毫米，请复核接缝。');
      if(group.versions>1)text.append(' 已比较 '+group.versions+' 份场景。'+(group.alternative?'有其他摆放版本，按整组匹配度选取。':''));
    }
    if(group.orbit){
      const open=link(group.orbit+'#from='+encodeURIComponent(active.asset),'打开三维组合 ↗');
      open.className='group-orbit';
      text.append(' ',open);
      if(isBridge){
        const table=link('Skybridge/bridge-paths.csv','桥面与净空 CSV');
        table.className='deck-table';
        table.download='bridge-paths.csv';
        text.append(' 在三维组合中选择桥面区段，检查净空和坡度。',table);
      }
    }
    if(group.joint){
      const j=group.joint;
      text.append(' 下图为独立件原位组合。拼装版调整了 '+j.tiers+' 个档位的 '+j.bodies+
        ' 个主体，跨楼冲突采样由 '+j.before+' 降至 '+j.after+'。拼装版只能整组按原位使用。');
      if(group.orbit){
        const seam=link(group.orbit+'#from='+encodeURIComponent(active.asset)+'&assembly=1','对比 '+j.samples+' 处接缝 ↗');
        seam.className='joint-orbit';
        text.append(' ',seam);
      }
    }
    const figures=make('div','','combo');
    figures.append(...triptych(group));
    const part=group.members[active.asset];
    const where=make('p','');
    if(isBridge){
      if(active.kind==='prop')where.append('本组使用所选道具 '+part.length+' 次。');
      else where.append('安放前后主体与道具的三角面数按原清单逐档复核。');
    }else{
      where.append('本栋绕 Y 轴旋转 '+part.quarter_turns*90+'°，再沿 X、Y、Z 平移 '+part.offset_m.map(n=>+n.toFixed(4)).join(' / ')+' 米。');
      where.append(' 源场景共 '+number(part.points)+' 个顶点，'+number(part.matched)+' 个与候选顶点相符。计入三角面上的对应位置后，'+number(part.surface_matched)+' 个与模型表面的距离小于 1 毫米。');
      if(!part.compatible)where.append(' 待核点共 '+number(part.points-part.surface_matched)+' 个，最大距离上界 '+(part.surface_gap_bound_m*1000).toFixed(2)+' 毫米。');
      if(part.bounds_review)where.append(' 轴对齐包围盒偏差 '+(part.bounds_error_m*1000).toFixed(2)+' 毫米，需核对外沿。');
      if(part.vertex_review)where.append(' 直接匹配的顶点不足 95%，请查看重新分面的区域。');
    }
    const metrics=Object.values(group.shapes).map((s,j)=>titles[j+1]+' '+(s.min_iou*100).toFixed(2)+'%');
    where.append(' 组合轮廓最小交并比为'+metrics.join('、')+'。');
    item.append(name,text,figures,where,make('p',Object.keys(group.members).map(human).join(' · ')));
    content.append(item);
  }
  $('views').replaceChildren(...nodes);
}
function triptych(group){
  return titles.map((stage,i)=>{
    const button=make('button','','fig');
    const img=document.createElement('img');
    const version=prior&&!group?'输入':'候选';
    const label=human(group?group.label:active.asset)+' · '+version+stage+' · 视角 '+camera;
    img.alt=label;
    img.width=img.height=group?640:432;
    img.addEventListener('error',()=>{
      img.replaceWith(make('i','预览文件缺失'));
      button.disabled=true;
    },{once:true});
    img.src=group?'assemblies/Group-'+encodeURIComponent(group.label)+'-'+i+camera+'.webp': (prior?'originals/':'previews/')+active.p+'/'+encodeURIComponent(active.asset)+'-'+i+camera+'.webp';
    const tag=make('span','');
    tag.append(make('b',stage+(i?' · LOD'+i:'')),make('em',group?'组合':prior?'输入':active.sides[i]+'²'));
    button.append(img,tag);
    button.title='放大'+label;
    button.addEventListener('click',()=>{
      $('big').src=img.src;
      $('big').alt=label;
      $('zoomName').textContent=label;
      $('zoom').showModal();
    });
    return button;
  });
}
function costPanel(){
  const panel=$('costPanel');
  panel.hidden=!include;
  if(!include)return;
  const parts=['主体','原生窗','玻璃','草地','水面'];
  const selected=active.lodParts.map(r=>r[prior?0:1]);
  const totals=prior?active.allBefore:active.all;
  const far=totals[2]-selected[2][0];
  const share=(far/totals[2]*100).toFixed(1);
  $('costTitle').textContent=(prior?'原始输入':'候选')+' · 三档构成';
  $('costNote').textContent='远景子网格 '+number(far)+' 面，占整件 '+share+'%。条形显示各档内部占比。';
  const base=make('tr','');
  base.append(make('th','构件'));
  selected.forEach((values,i)=>{
    const header=make('th',titles[i]);
    header.scope='col';
    const bar=make('div','','costBar');
    bar.setAttribute('aria-hidden','true');
    values.forEach((n,j)=>{
      if(!n)return;
      const segment=make('i','','part'+j);
      segment.style.flex=String(n)+' 1 0%';
      segment.title=parts[j]+' '+(n*100/totals[i]).toFixed(1)+'%';
      bar.append(segment);
    });
    header.append(bar);
    base.append(header);
  });
  $('costHead').replaceChildren(base);
  const rows=[];
  parts.forEach((label,i)=>{
    if(!selected.some(data=>data[i]))return;
    const row=make('tr','');
    const th=make('th','');
    th.scope='row';
    th.append(make('i','','costKey part'+i),label);
    row.append(th,...selected.map(data=>make('td',number(data[i]))));
    row.dataset.part=String(i);
    rows.push(row);
  });
  $('costRows').replaceChildren(...rows);
}
function table(){
  costPanel();
  toggle(['bodyOnly','include'],include?1:0);
  const before=include?active.allBefore:active.before;
  const after=include?active.all:active.body;
  const building=active.kind==='building';
  const budget=building&&!include;
  const items=titles.map((title,i)=>{
    const row=document.createElement('tr');
    const label=make('th',title);
    label.scope='row';
    const current=make('td','');
    current.append(make('strong',number(after[i])));
    const delta=after[i]-before[i];
    const diff=delta===0?'持平':(delta<0?'−':'+')+number(Math.abs(delta));
    const limit=i===1?Math.floor((after[0]-1)/2):500;
    const target=budget&&i?make('td','≤ '+number(limit),after[i]>limit?'warn':''):make('td','—');
    if(budget&&i&&after[i]>limit)target.textContent+=' ↑';
    row.append(label,make('td',number(before[i])),current,make('td',diff),target);
    return row;
  });
  $('rows').replaceChildren(...items);
  $('caption').textContent=include?'每档合计主体与该档实际存在的子网格，不含摆放的独立道具。':
    building?'中景低于近景的一半，远景不超过 500 个三角形。↑ 标出超出建议的档位。':'建筑主体的面数建议不适用于本项。';
}
const short=(v,n=3)=>String(+v.toFixed(n));
const tuple=v=>v.map(x=>short(x,4)).join('，');
function plotDiagram(m,mode) {
  const panel=$('siteDiagram'), read=$('siteRead');
  const plan=m.site?.plan, plot=m.plot, pl=plot.placement;
  const named=mode==='named', shifted=mode==='shifted';
  const dims=named?pl.named_cells:shifted?plot.allTiers.shifted:plot.allTiers.centered;
  const [cx,cz]=shifted?plot.allTiers.center:[0,0], [sx,sz]=dims;
  const x0=cx-sx*4,x1=cx+sx*4,z0=cz-sz*4,z1=cz+sz*4;
  const ext=plan?.external;
  const beds=plan?plan.beds.map(r=>r.map(([x,y])=>[x,-y])):[];
  const lawn=ext?ext.polygon.map(([x,y])=>[x,-y]):[];
  const pairs=[[x0,z0],[x1,z1],...plot.allTiers.xz,...lawn,...beds.flat()];
  const xs=pairs.map(v=>v[0]),zs=pairs.map(v=>v[1]);
  const X=Math.min(...xs),Z=Math.min(...zs), W=Math.max(...xs)-X,H=Math.max(...zs)-Z;
  const span=Math.max(W,H),pad=span*.065;
  const draw=(tag,attrs={},parent=svg)=>{
    const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
    if(parent)parent.append(el);
    return el;
  };
  const svg=draw('svg',{viewBox:[X-pad,Z-pad,W+2*pad,H+2*pad].join(' '),role:'img',
    'aria-label':'候选模型俯视投影，X 向右，Z 向下，地块 '+sx+' 乘 '+sz+' 格'},null);
  function line(xa,za,xb,zb,cls) {return draw('line',{x1:xa,y1:za,x2:xb,y2:zb,class:cls});}
  const box={x:x0,y:z0,width:8*sx,height:8*sz};
  draw('rect',{...box,class:'parcel'});
  for(let i=1;i<sx;i++)line(x0+8*i,z0,x0+8*i,z1,'tile');
  for(let j=1;j<sz;j++)line(x0,z0+8*j,x1,z0+8*j,'tile');
  const path=rings=>rings.map(r=>'M'+r.map(p=>p.join(' ')).join('L')+'Z').join('');
  draw('path',{d:path(plot.outline),'fill-rule':'evenodd',class:'roof'});
  if(beds.length)draw('path',{d:path(beds),class:'beds'});
  if(lawn.length)draw('path',{d:path([lawn]),class:'grass'});
  draw('rect',{...box,class:named&&plot.edges.length?'boundary outside':'boundary'});
  if(named)for(const face of plot.edges)for(const [a,b]of face.spans){
    const e=face.edge;
    const d=face.side.startsWith('X')?line(e,a,e,b,'overrun'):line(a,e,b,e,'overrun');
    draw('title',{},d).textContent=face.tier+' · '+face.side+' · '+short(face.maximum,3)+' 米';
  }
  if(X-pad<=0&&X+W+pad>=0&&Z-pad<=0&&Z+H+pad>=0) {
    const t=span*.019;
    line(-t,0,t,0,'pivot');line(0,-t,0,t,'pivot');
  }
  for(const [k,o] of Object.entries(m.site?.props||{})){
    const [x,,z]=o.offset;
    const circle=draw('circle',{cx:x,cy:z,r:span*.014,class:'marker'});
    draw('title',{},circle).textContent=human(k);
  }
  const dot=draw('circle',{cx:cx,cy:cz,r:span*.011,class:'picked',visibility:'hidden'});
  svg.addEventListener('click',e=>{
    const pos=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    if(pos.x<X-pad||pos.y<Z-pad||pos.x>X+W+pad||pos.y>Z+H+pad)return;
    dot.setAttribute('visibility','visible');dot.setAttribute('cx',pos.x);dot.setAttribute('cy',pos.y);
    const ix=Math.floor((pos.x-x0)/8),iz=Math.floor((pos.y-z0)/8);
    const loc=ix>=0&&iz>=0&&ix<sx&&iz<sz?'第 '+(ix+1)+' 列，第 '+(iz+1)+' 行':'格网以外';
    read.textContent='取点约 X '+short(pos.x,2)+' m，Z '+short(pos.y,2)+' m　·　'+loc;
  });
  read.textContent='点图读坐标　·　每格 8 米　·　+X 向右，+Z 向下';
  panel.replaceChildren(svg);
  $('siteSize').textContent=dims.join(' × ')+' 格　'+(sx*8)+' × '+(sz*8)+' m';
  const center=shifted?'地块中心移至 X '+short(cx)+'、Z '+short(cz)+' 米。模型原点保持不变，使用共享坐标的楼群应一起核对。':
      named?'地块尺寸来自文件名，按当前原点居中。':'按当前原点和三个距离档的全部网格计算，未额外留出道路或检修空间。';
  $('siteCenter').textContent=center;
  for(const el of $('siteModes').querySelectorAll('button'))el.setAttribute('aria-pressed',String(el.value===mode));
}
function siteGuide(m){
  const plot=m.plot, site=m.site, info=$('siteInfo'), legend=$('siteLegend');
  $('site').hidden=!(plot||site);
  if(!plot&&!site)return;
  $('siteTitle').textContent=plot?'地块、地基与摆放参考':'灯具发光点与编辑器效果';
  $('siteVisual').hidden=!plot;
  info.replaceChildren();
  const say=t=>info.append(make('p',t));
  if(plot){
    const pl=plot.placement, plan=site?.plan;
    $('siteNamed').hidden=!pl.named_cells;
    legend.textContent='深色为候选近景的俯视轮廓，十字为原点。'+(plan?'绿色为草地区域。':'')+
      (Object.keys(site?.props||{}).length?'橙点为独立道具。':'')+'轮廓精度约 '+short(plot.pixel_m,3)+' 米 / 像素。地块尺寸按实际顶点计算。';
    plotDiagram(m,pl.named_cells?'named':'centered');
    if(plot.edges.length){
      info.append(make('p','按名称居中时，橙色粗线标出外伸位置。保持原点，三个距离档都纳入地块需至少 '+plot.allTiers.centered.join(' × ')+' 格。','warn'));
      for(const [tier,label]of [['Main','近景'],['LOD1','中景'],['LOD2','远景']]){
        const tags=plot.edges.filter(e=>e.tier===tier);
        if(!tags.length)continue;
        const bounds=tags.map(e=>({X_min:'−X',X_max:'+X',Z_min:'−Z',Z_max:'+Z'}[e.side]));
        say(label+' · '+[...new Set(bounds)].join('、')+' 最大外伸 '+short(Math.max(...tags.map(e=>e.maximum)),3)+
          ' 米。地块外的几何标高 '+short(Math.min(...tags.map(e=>e.low)),3)+' 至 '+short(Math.max(...tags.map(e=>e.high)),3)+' 米。');
      }
      say('标高从地块边界外 1 毫米处算起。请对照地面、邻楼和斜坡验收。');
    }
    say('高度范围 '+pl.grade_bounds_m.map(x=>short(x,3)).join(' 至 ')+' 米。主体在零标高上有 '+number(pl.terrain_plane_faces)+' 个水平三角面，朝下的有 '+number(pl.downward_ground_faces)+' 个。');
    say(pl.downward_ground_faces?'底部朝下面可能抑制自动地基。请在平地、斜坡分别检查悬空、穿地和台阶。':'请在编辑器中检查自动地基和坡地衔接。');
    if(m.ground&&m.orbit){
      const g=Object.values(m.ground);
      const note=make('p','朝下底面的合并投影面积（近、中、远）为 '+g.map(t=>short(t.area,3)).join('、')+' ㎡。');
      if(new Set(g.map(t=>Boolean(t.down))).size>1)note.append(' 三档底面有差异，请在坡地核对切换。');
      if(g.some(t=>!t.down&&t.wideDown))note.append(' 部分网格在 0.01 和 0.1 毫米容差下结论有变化。');
      note.append('　',link(m.orbit+'#grade=1','三维查看底面与坡地 ↗'),'　',link('ground.csv','底面表'));
      info.append(note);
    }
    if(plan){
      say((plan.raised?'模型自带 '+plan.beds.length+' 处抬高草台，草面标高 '+plan.height+' 米。':
          '场地需单独绘制 '+plan.beds.length+' 片地表草地，近中景有路缘，远景已简化。')+
          '合计 '+short(plan.area,2)+' 平方米，混凝土边缘高 '+plan.curb+' 米。');
      if(plan.external){
        const note=make('p','另有 '+short(plan.external.area,2)+' 平方米的地块外草坪参考。此区域不包含在 FBX 中。');
        note.append(' ',link('https://www.openstreetmap.org/copyright','© OpenStreetMap contributors · ODbL'));
        info.append(note);
      }
      for(const [k,v] of Object.entries(site.props)){
        const q=Object.values(v.checks);
        const note=make('p','');
        note.append(link('#id='+encodeURIComponent('Columbia/'+k),human(k)), '　X，Y，Z = ('+tuple(v.offset)+') 米。三档最小投影净距 '+
          short(Math.min(...q.map(t=>t.min_projected_clearance_m)))+' 米。');
        if(v.source_key==='statue')note.append(' 雕像位置为估算，尚无现场测绘坐标。');
        if(m.p==='Next')note.append(' 道具来自哥大原仓库。');
        info.append(note);
      }
    }
  }
  if(site?.lights){
    say('按 FBX 局部坐标设置灯光效果。贴图只提供发光表面，光照和亮度仍需在编辑器里调整。');
    site.lights.forEach((v,i)=>{
      const err=Math.max(...Object.values(site.emission).map(x=>x.anchors[i].center_error_m));
      say('点位 '+(i+1)+'　X，Y，Z = ('+tuple(v.local)+') 米'+(v.cct?'，参考色温 '+v.cct+' K':'')+'。三档发光区域中心的最大偏差 '+short(err*1000,2)+' 毫米。');
    });
  }
  const links=make('p','');
  if(plot)links.append(link('lots.csv','全部地块'),'　');
  if(plot?.edges.length)links.append(link('lot-edges.csv','三档越界位置'),'　');
  if(site?.plan)links.append(link('site-surfaces.csv','草地多边形'),'　');
  if(Object.keys(site?.props||{}).length)links.append(link('site-props.csv','道具坐标'),'　');
  if(site?.lights)links.append(link('light-anchors.csv','光源坐标'),'　');
  if(site)links.append(link('site-plans.json','来源与检测明细'));
  info.append(links);
}
$('siteModes').addEventListener('click',e=>{
  if(e.target.tagName==='BUTTON'&&active?.plot)plotDiagram(active,e.target.value);
});

function comparisons(m){
  $('outlines').hidden=!m.contours;
  const area=$('comparison');
  area.replaceChildren();
  for(const row of m.contours||[]){
    const box=make('figure','');
    const isBody=row.scope==='body';
    const n=row.level==='LOD1'?1:2;
    const detail=(isBody?'主体':'整件')+' · '+titles[n];
    const s=row.stats;
    const difference='仅近景 '+number(row.pixels[0])+'，仅'+titles[n]+' '+number(row.pixels[1])+' 像素';
    const pose='方位 '+s.worst_azimuth+'°，仰角 '+s.worst_elevation+'°';
    const img=make('img','');
    img.width=256;img.height=256;img.loading='lazy';
    img.alt=detail+'与近景的轮廓差异，'+difference;
    img.src=row.image;
    const caption=make('figcaption','');
    caption.append(make('b',detail+' '+(s.min_iou*100).toFixed(2)+'%'),
      make('span',pose),make('span',difference));
    if(m.orbit){
      const args=new URLSearchParams({lod:n,scope:row.scope,az:s.worst_azimuth,el:s.worst_elevation});
      const anchor=link(m.orbit+'#'+args,'三维看此角度 ↗');
      anchor.setAttribute('aria-label',detail+' · '+pose+' · 打开三维复核');
      caption.append(anchor);
    }
    box.append(img,caption);
    area.append(box);
  }
}
function details(){
  const m=active;
  $('title').textContent=human(m.asset);
  $('name').textContent=m.asset;
  $('summary').replaceChildren(make('span',m.project+' / '+m.type),make('span',stateNames[m.status],'status '+m.status));
  const issues=[...m.alerts.map(x=>make('li',x,'warn')),...m.notes.map(x=>make('li',x)),...m.special.map(x=>make('li',x))];
  if(!issues.length)issues.push(make('li','未发现本轮静态检查异常，仍需在编辑器中核对材质、摆放和分档切换。'));
  $('next').textContent=m.alerts.length?'需要处理':'检查提示';
  $('remarks').replaceChildren(...issues);
  $('actions').replaceChildren(...(m.edits.length?m.edits:['保留原有几何与贴图，重新校验文件关系。']).map(x=>make('li',x)));
  const root='Ready/'+m.p+'/';
  const dir=root+m.dir.split('/').map(encodeURIComponent).join('/')+'/';
  const first=make('p','');
  first.append(link(root,'Project Root'),'　',link(dir,'Assets Folder'),'　',link(dir+'settings.json','settings.json'));
  const text=make('p','尺寸（宽 × 高 × 深） '+m.size.join(' × ')+' m'+
    (m.lot?'　居中包围盒至少 '+m.lot.join(' × ')+' 格':'')+(m.named?'　名称标注 '+m.named.join(' × ')+' 格':''));
  const info=make('p',m.count+' 个 FBX，引用 '+m.maps+' 张实际贴图。贴图边长以像素计。');
  info.append('　',link('texture-bindings.csv','逐档贴图对应表'));
  const deps=make('details','');
  if(m.outsideMaps.length){
    deps.className='dependencies';
    deps.append(make('summary','需另保留 '+m.outsideMaps.length+' 张跨目录贴图'));
    deps.append(make('p','保留 Project Root 下的相对路径。只取这一件时，用合包内的提取工具把共享文件一并带出。'));
    const list=make('ul','');
    for(const path of m.outsideMaps){
      const li=make('li','','path');
      li.append(link(root+path.split('/').map(encodeURIComponent).join('/'),path));
      list.append(li);
    }
    deps.append(list);
    deps.append(make('p','在五仓合包解压目录运行。将 FILE.zip 和 SHA256 换成原 ZIP 路径和已核对的完整摘要，目标目录须尚不存在。'));
    deps.append(make('p','python -B selection/asset_subset.py FILE.zip SHA256 '+m.p+' ../'+m.p+'-pick '+m.asset,'path'));
  }
  const extra=make('p','');
  extra.append(link(m.p+'/assessment.json','测量记录'),'　',link(m.p+'/build.json','修复记录'),'　',link(m.p+'/output_sha256.json','输出 SHA-256'));
  extra.append('　',link(m.p+'/blender-readback.json','Blender 回读'));
  if(m.p==='Chicago')extra.append('　',link('Chicago/assemblies.json','组装依据'),'　',link('placement-studies.csv','场景版本比较'),'　',link('assembly-residuals.csv','组合偏差坐标'));
  if(m.sheets.length||m.windows.length)extra.append('　',link(m.p+'/exposure.json','窗前及表面检查'));
  comparisons(m);
  const tests=$('geometryChecks');
  tests.replaceChildren();
  if(m.finishes){
    const bridge=m.kind==='bridge';
    const primary=bridge?82:57;
    const n=m.finishes[0].supplement;
    tests.append(make('p','每档预设 '+primary+' 个主视角和 '+n+' 个补充视角'+(bridge?'，包含桥底':'')+
      '。只对有同向重叠的面片检查颜色和法线。每个视角按冲突像素计数，跨视角累加。'));
    for(const r of m.finishes){
      const show=(a,b)=>a===b?number(b)+' 次':number(a)+' → '+number(b)+' 次';
      const change=r.changed?'最小轮廓交并比 '+(100*r.iou).toFixed(2)+'%，深度变化超过 1 毫米的像素 '+number(r.depth)+' 个。'+
        (r.rays?'核对 '+number(r.rays)+' 个窗后探针。':''):'';
      const scene=r.placements?'整组取景预设 '+r.groupViews+' 个方向，共 '+r.placements+' 个实例，本体内部 '+show(r.placedBefore,r.placedAfter)+'。':'';
      const profile=r.comparisons?'补修前后对比 '+r.comparisons+' 个视角，最大可见深度差 '+(r.maxChange*1000).toFixed(4)+' 毫米。':'';
      tests.append(make('p',r.level+' · 主视角 '+show(r.before,r.after)+'，补充视角 '+show(r.supplementalBefore,r.supplementalAfter)+'。'+scene+change+profile,
        (r.after||r.extra||r.depth||r.supplementalAfter||r.placedAfter||(r.changed&&r.iou<1))?'warn':''));
    }
    if(m.finishes.some(r=>r.comparisons))tests.append(make('p','主视角从表面修复前开始对比。补充视角和整组取景从首轮修复后开始对比，部分角度重合，次数不能相加。'));
  }
  if(m.orbit&&m.sightlines&&Object.keys(m.sightlines).length){
    const block=make('p','整栋视线 · 所有原生窗面均检查到主体外部，包含前方 0.5 米内没有障碍的窗面。选档位可逐面定位。');
    for(const [tag,v]of Object.entries(m.sightlines)){
      const level=Number(tag[1]);
      const label=['近景','中景','远景'][level]+' '+number(v.triangles-v.unknown)+' / '+number(v.triangles)+' 片有视线';
      block.append(make('br'),link(m.orbit+'#source=0&lod='+level+'&sight=1',label+' ↗'));
      if(v.unknown)block.append('。未确认的三角形共 '+Number(v.unresolved.toFixed(5))+' 平方米。');
      if(v.inside)block.append('其中 '+number(v.inside)+' 片位于封闭实体内。');
    }
    block.append(make('br'),'主体背面也会阻挡采样。单条视线只代表局部，实际显隐需进游戏核对。 ',link('window-sightlines.csv','整栋视线表'));
    tests.append(block);
  }
  if(m.orbit&&m.windowCuts&&Object.keys(m.windowCuts).length){
    const block=make('p','单件窗面与主体的交线按三角形对统计。窗台、分格条和挑檐也会穿过窗面。');
    for(const [tag,value]of Object.entries(m.windowCuts)){
      const level=Number(tag[1]);
      const label=['近景','中景','远景'][level]+' '+number(value)+' 对';
      block.append('　',link(m.orbit+'#source=0&lod='+level+'&cuts=1',label+' ↗'));
    }
    block.append('　',link('window-crossings.csv','下载交线表'));
    tests.append(block);
  }
  for(const row of m.windows) {
    tests.append(make('p',row.stage+' · 窗后 3 米内有正向遮挡的采样点 '+number(row.covered)+' / '+number(row.probes)+
      (Number.isFinite(row.depth)?'，最大距离 '+row.depth.toFixed(3)+' 米。':'。')));
  }
  for(const row of m.panes){
    const detail=make('p',row.stage+' · 原生窗使用 '+row.cells+' 个房间格。Blender 读回的单精度贴图坐标与导出值一致。');
    if(row.coverage!==null)detail.append(' 单片 UV 与近景的最低重合率为 '+(Math.min(row.coverage,1)*100).toFixed(3)+'%。');
    if(row.inPlane>0.003)detail.append(' 沿窗面最大偏移 '+(row.inPlane*1000).toFixed(1)+' 毫米。');
    if(row.areaContact>0)detail.append(' 同平面接缝重叠面积按面片对累加为 '+(+((row.areaContact*1e6).toFixed(3)))+' 平方毫米。');
    tests.append(detail);
    if(row.blocked)tests.append(make('p',row.stage+' · 向窗前 0.5 米检查，正面所有采样点均被挡住的窗面有 '+number(row.blocked)+' 个。其中 '+number(row.oblique)+' 个能从斜角看到，余下 '+number(row.unseen)+' 个共 '+(+row.area.toFixed(4))+' 平方米。仅统计本栋主体。'));
    if(row.noExterior)tests.append(make('p',row.stage+' · 另向模型上方和四周检查整条视线。有 '+number(row.noExterior)+' 个正面受挡的窗面未找到完全畅通的方向，合计 '+(+row.noExteriorArea.toFixed(4))+' 平方米。此检查将背面也视作障碍，需要对照实际渲染。'));
    if(row.offset>0.001)tests.append(make('p',row.stage+' · 与近景同一房间图格重合的位置，沿窗面法线的最大偏移为 '+(row.offset*1000).toFixed(1)+' 毫米。'));
  }
  for(const row of m.sheets){
    const f=row.floor;
    const text=make('p',row.stage+' · '+row.label+' UV 最大拉伸比 '+row.stretch.toFixed(5)+'。');
    if(row.areaContact>0)text.append(' 同平面接缝按面片对累计 '+(row.areaContact*1e6).toFixed(3)+' 平方毫米。');
    if(f.checked)text.append(' 下方有支撑的采样点 '+number(f.support_hits)+' / '+number(f.checked)+'，间距 '+(f.min_gap_m*1000).toFixed(1)+' 至 '+(f.max_gap_m*1000).toFixed(1)+' 毫米。');
    if(f.beyond_01mm_m2>1e-6)text.append(' 按水平面投影计算，仍需核对 '+f.beyond_01mm_m2.toFixed(5)+' 平方米的边缘。');
    tests.append(text);
  }
  for(const row of m.shapes) {
    tests.append(make('p',row.stage+' · 24 个视角中，含子网格的轮廓与近景最小交并比为 '+(row.iou*100).toFixed(2)+'%。'));
  }
  if(m.p==='Skybridge')extra.append('　',link(m.p+'/assembly-placement.json','天桥安放清单'),'　',link(m.p+'/assembly-audit.json','装配核验'));
  if(m.hasAlpha)extra.append('　',link(m.p+'/alpha-coverage.json','镂空复核'));
  if(m.p==='Next')extra.append('　',link(m.p+'/placement/actual-ground-and-lamp-placement-plan.json','地面与灯具位置'));
  $('files').replaceChildren(first,make('p',root+m.dir,'path'),text,info,...(m.outsideMaps.length?[deps]:[]),extra,make('p','输入提交 '+m.revision,'path'));
  siteGuide(m);
  drawImages();
  table();
}
function select(id,historyMode='push',warn=false) {
  const found=visible.find(m=>m.id===id);
  const old=active;
  active=found||visible[0]||null;
  if(old!==active){$('assemblies').open=false;$('site').open=false;}
  $('alert').textContent=warn&&id&&!found?'地址中的记录与当前清单或筛选条件不匹配。已显示可用结果。':'';
  $('detail').hidden=!active;
  $('empty').hidden=!!active;
  if(active) {
    let chosen=null;
    for(const b of $('list').children){
      const hit=b.dataset.id===active.id;
      b.setAttribute('aria-current',String(hit));
      if(hit)chosen=b;
    }
    $('mobile').value=active.id;
    if(chosen&&chosen.offsetHeight){
      const parent=$('list').getBoundingClientRect(),rect=chosen.getBoundingClientRect();
      if(rect.top<parent.top||rect.bottom>parent.bottom)$('list').scrollTop+=rect.top-parent.top-3;
    }
    details();
  }
  if(historyMode)url(historyMode);
}
function restore(){
  const p=new URLSearchParams(location.hash.slice(1));
  for(const k of fields){
    const input=$(k),v=(p.get(k)||'').slice(0,120);
    input.value=v;
    if(input.tagName==='SELECT'&&input.selectedIndex<0)input.value='';
  }
  camera=p.get('view')==='B'?'B':'A';
  include=p.get('all')==='1';
  prior=p.get('source')==='1';
  filter();
  select(p.get('id'),'replace',true);
}
$('siteLinks').hidden=!record.hasSites;
$('finishLinks').hidden=!record.hasFinishes;
$('precisionLinks').hidden=!record.hasPrecision;
$('campusLinks').hidden=!record.counts.Chicago;
summary();
$('filter').addEventListener('submit',e=>e.preventDefault());
fields.forEach(k=>$(k).addEventListener(k==='search'?'input':'change',()=>{
  if(k==='tag'&&['totalMid','totalFar'].includes($('tag').value)){
    include=true;prior=false;
  }
  filter();
  select(active?.id,k==='search'?'replace':'push');
}));
$('filter').addEventListener('reset',e=>{
  e.preventDefault();
  for(const k of fields)$(k).value='';
  camera='A';prior=false;include=false;filter();select(null);
});
$('reset2').onclick=()=>{$('filter').reset();$('search').focus();};
$('mobile').onchange=()=>select($('mobile').value);
$('list').addEventListener('keydown',e=>{
  if(!['ArrowDown','ArrowUp','Home','End'].includes(e.key))return;
  e.preventDefault();
  const children=[...$('list').children];
  let i=children.indexOf(e.target);
  if(e.key==='Home')i=0;
  if(e.key==='End')i=children.length-1;
  if(e.key==='ArrowDown')i=Math.min(children.length-1,i+1);
  if(e.key==='ArrowUp')i=Math.max(0,i-1);
  children[i]?.focus();
  if(children[i])select(children[i].dataset.id,'replace');
});
['revised','prior'].forEach((k,i)=>$(k).onclick=()=>{prior=!!i;drawImages();costPanel();url('push');});
['ca','cb'].forEach((k,i)=>$(k).onclick=()=>{camera=i?'B':'A';drawImages();url('push');});
['bodyOnly','include'].forEach((k,i)=>$(k).onclick=()=>{include=!!i;table();url('push');});
$('close').onclick=()=>$('zoom').close();
window.addEventListener('popstate',restore);
restore();
