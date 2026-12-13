(()=>{
"use strict";
const T=window.THREE;
// model.js
// Geometry and kinematics. Coordinates here use the film's right-handed Z-up frame.
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const ease=(t,a,b)=>{const q=clamp((t-a)/(b-a),0,1);return q*q*(3-2*q)};
const PI=Math.PI;
async function inflate(code,Type=Uint8Array){
  const s=atob(code),bytes=new Uint8Array(s.length);
  for(let i=0;i<s.length;i++)bytes[i]=s.charCodeAt(i);
  const input=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Type(await new Response(input).arrayBuffer());
}
async function decodeModel(raw) {
  const [rows,delta,bagLarge,bagSmall,vis,img]=await Promise.all([
    inflate(raw.parts,Float32Array),inflate(raw.samples,Int32Array),
    pouch(raw.bags['-2']),pouch(raw.bags['-3']),inflate(raw.visibility),
    new Promise((ok,bad)=>{const a=new Image();a.onload=()=>ok(a);a.onerror=bad;a.src=raw.labels;})
  ]);
  const len=raw.duration*raw.rate+1;
  if(delta.length!==len*raw.fields || rows.length%20!==0)throw Error('Incomplete assembly record');
  const table=new Float32Array(delta.length);
  for(let i=0;i<raw.fields;i++){
    let n=0;
    for(let j=0;j<len;j++){
      n+=delta[i*len+j]; table[j*raw.fields+i]=n*1e-6;
    }
  }
  let image=img;
  // Keep the same atlas coordinates at half resolution on memory-limited phones.
  if(compact && (navigator.deviceMemory||4)<=4){
    const scaled=document.createElement('canvas');scaled.width=img.width/2;scaled.height=img.height/2;
    const ctx=scaled.getContext('2d');ctx.imageSmoothingQuality='high';ctx.drawImage(img,0,0,scaled.width,scaled.height);image=scaled;
  }
  const atlas=new T.Texture(image);
  atlas.flipY=false;atlas.colorSpace=T.SRGBColorSpace;atlas.anisotropy=8;atlas.needsUpdate=true;
  const skyField=new T.Data3DTexture(vis,240,144,84);
  skyField.format=T.RedFormat;skyField.type=T.UnsignedByteType;skyField.unpackAlignment=1;
  skyField.minFilter=T.LinearFilter;skyField.magFilter=T.LinearFilter;skyField.needsUpdate=true;
  raw.parts=raw.samples=raw.bags=raw.labels=raw.visibility=null;
  return {rows,table,bagLarge,bagSmall,atlas,skyField};
}
function createGeometry(p,n,idx,uv){
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.Float32BufferAttribute(p,3));
  g.setAttribute('normal',new T.Float32BufferAttribute(n,3));
  g.setAttribute('uv',new T.Float32BufferAttribute(uv||new Float32Array(p.length/3*2),2));
  g.setIndex(idx);
  return g;
}
async function pouch(data){
  const [v,i]=await Promise.all([inflate(data.verts,Int16Array),inflate(data.facets,Uint16Array)]);
  const p=[],n=[],uv=[];
  for(let k=0;k<v.length;k+=8){
    p.push(v[k]/160000,v[k+1]/220000,v[k+2]/460000);
    n.push(v[k+3]/32767,v[k+4]/32767,v[k+5]/32767);
    uv.push(v[k+6]/30000,v[k+7]/30000);
  }
  return createGeometry(p,n,new T.BufferAttribute(i,1),uv);
}
// Parametric fillets use exactly the original extents and edge radii. The shader
// projects this shared template onto each instance's inner box and surface normal.
function template(){
  const p=[],n=[],ix=[];
  const vert=(v,d)=>{p.push(...v);n.push(...d);return p.length/3-1};
  function tri(a,b,c){
    const A=new T.Vector3().fromArray(p,a*3).addScaledVector(new T.Vector3().fromArray(n,a*3),.1);
    const B=new T.Vector3().fromArray(p,b*3).addScaledVector(new T.Vector3().fromArray(n,b*3),.1);
    const C=new T.Vector3().fromArray(p,c*3).addScaledVector(new T.Vector3().fromArray(n,c*3),.1);
    if(B.sub(A).cross(C.sub(A)).dot(new T.Vector3().fromArray(n,a*3))<0)ix.push(a,c,b);
    else ix.push(a,b,c);
  }
  const quad=(a,b,c,d)=>{tri(a,b,c);tri(a,c,d)};
  return {vert,tri,quad,finish:()=>createGeometry(p,n,ix)};
}
function filletBox(steps) {
  const g=template(),sides=[-1,1],cache=new Map();
  const vtx=(sign,w)=>{
    const key=sign.join(',')+';'+w.join(',');
    if(cache.has(key))return cache.get(key);
    const l=Math.hypot(...w),i=g.vert(sign,w.map((q,j)=>sign[j]*q/l));
    cache.set(key,i);return i;
  };
  for(const x of sides)for(const y of sides)for(const z of sides){
    const s=[x,y,z],v=(i,j)=>vtx(s,[i,j,steps-i-j]);
    for(let i=0;i<steps;i++)for(let j=0;j<steps-i;j++){
      g.tri(v(i,j),v(i+1,j),v(i,j+1));
      if(i+j+1<steps)g.tri(v(i+1,j),v(i+1,j+1),v(i,j+1));
    }
  }
  for(let d=0;d<3;d++){
    const u=(d+1)%3,h=(d+2)%3;
    for(const x of sides){
      const v=(y,z)=>{const s=[],w=[0,0,0];s[d]=x;s[u]=y;s[h]=z;w[d]=steps;return vtx(s,w)};
      g.quad(v(1,1),v(1,-1),v(-1,-1),v(-1,1));
      for(const y of sides){
        const f=(z,t)=>{const s=[],w=[0,0,0];s[d]=x;s[u]=y;s[h]=z;w[d]=t;w[u]=steps-t;return vtx(s,w)};
        for(let i=0;i<steps;i++)g.quad(f(1,i),f(1,i+1),f(-1,i+1),f(-1,i));
      }
    }
  }
  return g.finish();
}
function filletRoller(segments,bevelSteps){
  const g=template(),rows=[];
  for(const z of [-1,1]){
    const center=g.vert([0,0,z],[0,0,z]);
    for(let j=0;j<=bevelSteps;j++){
      const alpha=(z<0?1-j/bevelSteps:j/bevelSteps)*PI/2;
      const row=[];
      for(let i=0;i<segments;i++){
        const theta=2*PI*i/segments,x=Math.cos(theta),y=Math.sin(theta);
        row.push(g.vert([x,y,z],[x*Math.cos(alpha),y*Math.cos(alpha),z*Math.sin(alpha)]));
      }
      if((z<0&&j===0)||(z>0&&j===bevelSteps)){
        for(let i=0;i<segments;i++)g.tri(center,row[i],row[(i+1)%segments]);
      }
      rows.push(row);
    }
  }
  for(let j=1;j<rows.length;j++)for(let i=0;i<segments;i++){
    const a=rows[j-1],b=rows[j],k=(i+1)%segments;
    g.quad(a[i],a[k],b[k],b[i]);
  }
  return g.finish();
}
function railGeometry(track,L,steps){
  const [radius,width,z,height]=track;
  const bevel=Math.min(.001,width*.44,height*.44);
  const pos=[],normal=[],idx=[],section=[];
  for(let j=0;j<4;j++){
    const a=j*PI/2;
    for(let h=0;h<=2;h++){
      const q=a+h*PI/4,dx=Math.cos(q),dy=Math.sin(q);
      section.push([Math.sign(Math.cos(a+PI/4))*(width*.5-bevel)+bevel*dx,
        Math.sign(Math.sin(a+PI/4))*(height*.5-bevel)+bevel*dy,dx,dy]);
    }
  }
  for(let side=0;side<2;side++)for(let i=0;i<=steps;i++){
    const a=side*PI-PI/2+i*PI/steps,x=Math.cos(a),y=Math.sin(a);
    for(const [dr,dz,rad,nz] of section){
      pos.push((side?-L:L)+(radius+dr)*x,(radius+dr)*y,z+dz);
      normal.push(rad*x,rad*y,nz);
    }
  }
  const m=section.length,count=2*(steps+1);
  for(let i=0;i<count;i++)for(let j=0;j<m;j++){
    const k=(j+1)%m,next=(i+1)%count;
    const a=i*m+j,b=next*m+j,c=next*m+k,d=i*m+k;
    idx.push(a,b,c,a,c,d);
  }
  return createGeometry(pos,normal,idx);
}
function readMotion(raw,table,u){
  const matrices=Array.from({length:69},()=>new T.Matrix4());
  const samples=new Float32Array(raw.fields);
  const evaluate=(time)=>{
    const ft=clamp(time*raw.rate,0,raw.rate*raw.duration);
    const fr=Math.min(Math.floor(ft),raw.rate*raw.duration-1);
    const k=fr*raw.fields,v=ft-fr;
    for(let i=0;i<raw.fields;i++)samples[i]=table[k+i]+(table[k+raw.fields+i]-table[k+i])*v;
    for(let i=0;i<20;i++){
      const j=5*i,x=samples[j],y=samples[j+1],z=samples[j+2];
      const len=1/Math.hypot(samples[j+3],samples[j+4]),c=samples[j+3]*len,s=samples[j+4]*len;
      const basis=matrices[i*2+1].set(c,-s,0,x, s,c,0,y, 0,0,1,0, 0,0,0,1);
      matrices[2*i+2].copy(basis).elements[14]=z;
    }
    // Hidden parcels are lifted out of the draw volume, never interpolated
    // between storage and a visible feed position.
    for(let j=0;j<4;j++){
      const a=100+j*12,m=matrices[65+j];
      if(table[k+a+11]<0 || samples[a+11]<0){
        m.makeTranslation(0,0,-1000);
      } else {
        m.set(samples[a],samples[a+1],samples[a+2],samples[a+3],
          samples[a+4],samples[a+5],samples[a+6],samples[a+7],
          samples[a+8],samples[a+9],samples[a+10],samples[a+11],0,0,0,1);
      }
      u.beltShift.value[raw.ids[j]]=samples[148+j];
      u.cargoInverse.value[j].copy(m).invert();
    }
    let scan=0,confirmed=0;
    for(const onset of raw.scans){
      scan+=ease(time,onset-.342,onset-.21)*(1-ease(time,onset+.187,onset+.295));
      confirmed+=ease(time,onset+.115,onset+.18)*(1-ease(time,onset+.896,onset+1.16));
    }
    u.feedPhase.value=samples[152];
    u.clockS.value=time;
    u.signals.value.set(scan,confirmed,ease(time,raw.scans[0]+.138,raw.scans[0]+.283),ease(time,raw.scans[1]+.13,raw.scans[1]+.283));
  };
  return {matrices,evaluate};
}

// A second index list only. It reuses the original mailer vertices and seams.
function movingBagIndex(width,height){
  const idx=[],count=width*height;
  for(const offset of [0,count]){
    for(let y=0;y<height-1;y+=2)for(let x=0;x<width-1;x+=2){
      const a=offset+y*width+x,b=a+2,c=a+2*width,d=c+2;
      if(!offset)idx.push(a,b,c,c,b,d);else idx.push(c,b,a,d,b,c);
    }
  }
  const loop=[];
  for(let x=0;x<width-1;x+=2)loop.push(x);
  for(let y=0;y<height-1;y+=2)loop.push(y*width+width-1);
  for(let x=width-1;x>0;x-=2)loop.push((height-1)*width+x);
  for(let y=height-1;y>0;y-=2)loop.push(width*y);
  for(let i=0;i<loop.length;i++){
    const a=loop[i],b=loop[(i+1)%loop.length];
    idx.push(a,a+count,b,b,a+count,b+count);
  }
  return new T.Uint16BufferAttribute(idx,1);
}
function buildMachine(raw,data,surfaces,compact) {
  const root=new T.Group();
  root.name='旋转式播种墙分拣机';
  root.rotation.x=-PI/2;
  const {matrices,evaluate}=readMotion(raw,data.table,surfaces.uniforms);
  const groups=new Map(),dynamic=[],batches=[],bounds=[];
  const row=data.rows;
  function add(name,kind,dim,r,g,b,mat,tag,gid,m){
    let list=groups.get(name);
    if(!list)groups.set(name,list={kind,entries:[]});
    list.entries.push({dim,tint:new T.Color().setRGB(r,g,b,T.SRGBColorSpace),mat,tag,gid,m});
    if(gid===0&&kind!==-1&&kind!==-3&&kind!=='rail'){
      for(const i of [-.5,.5])for(const j of [-.5,.5])for(const k of [-.5,.5]){
        const v=new T.Vector3(i*dim[0],j*dim[1],k*dim[2]).applyMatrix4(m);
        bounds.push(v.x,v.z,-v.y);
      }
    }
  }
  for(let i=0;i<row.length;i+=20){
    const k=row[i],dim=row.slice(i+10,i+14),color=row.subarray(i+14,i+17);
    const a=new T.Vector3().fromArray(row,i+4),b=new T.Vector3().fromArray(row,i+7);
    const m=new T.Matrix4().makeBasis(a,b,new T.Vector3().crossVectors(a,b)).setPosition(row[i+1],row[i+2],row[i+3]);
    const name=k===0?(dim[3]>.0055?'soft':dim[3]>.0024?'medium':'flat'):String(k);
    add(name,k,dim,...color,row[i+17],row[i+19],row[i+18],m);
  }
  for(let i=0;i<raw.tracks.length;i++){
    const tr=raw.tracks[i],hex=parseInt(tr[4],16);
    add('rail'+i,'rail',[2,2,2,0],(hex>>16)/255,(hex>>8&255)/255,(hex&255)/255,tr[5],128+i,0,new T.Matrix4());
  }
  const plane=()=>new T.PlaneGeometry(2,2);
  const geometry=(name,kind,low)=>{
    if(kind===-1)return plane();
    if(kind===-2)return data.bagLarge;
    if(kind===-3)return data.bagSmall;
    if(kind==='rail')return railGeometry(raw.tracks[Number(name.slice(4))],raw.L,low?64:136);
    if(kind===0)return filletBox(name==='soft'?(low?2:4):name==='medium'?(low?1:2):1);
    const segments=kind<=8?kind:low?kind:kind<=16?24:kind<=24?36:kind<=32?40:64;
    return filletRoller(segments,!low&&kind>=24?2:1);
  };
  for(const [name,{kind,entries}] of groups){
    entries.sort((a,b)=>a.gid-b.gid);
    const n=entries.length;
    const geo=geometry(name,kind,compact);
    const mesh=new T.InstancedMesh(geo,surfaces.material,n);
    mesh.name='Parts / '+name;mesh.frustumCulled=false;
    mesh.castShadow=kind!==-1;mesh.receiveShadow=true;
    mesh.customDepthMaterial=surfaces.depth;
    const dims=new Float32Array(n*4),params=new Float32Array(n*4);
    const mobile=[];
    entries.forEach(({dim,tint,mat,tag,gid,m},j)=>{
      const [metal,rough]=properties(mat,tint,dim);
      params.set([metal,rough,mat,tag],j*4);dims.set(dim,j*4);
      mesh.setColorAt(j,tint);mesh.setMatrixAt(j,m);
      if(gid)mobile.push([j,matrices[gid],m]);
    });
    if(mobile.length){
      mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      dynamic.push({mesh,parts:mobile});
    }
    geo.setAttribute('iSize',new T.InstancedBufferAttribute(dims,4));
    geo.setAttribute('iSurface',new T.InstancedBufferAttribute(params,4));
    if(kind===-1)mesh.renderOrder=3;
    root.add(mesh);batches.push(mesh);
  }
  const product=new T.Matrix4();
  function update(t){
    evaluate(t);
    for(const {mesh,parts} of dynamic){
      for(let i=0;i<parts.length;i++){
        const [j,global,local]=parts[i];
        mesh.setMatrixAt(j,product.multiplyMatrices(global,local));
      }
      mesh.instanceMatrix.needsUpdate=true;
    }
  }
  // Include the entire swept outer envelope in camera framing.
  for(const s of [-1,1])for(let j=0;j<=36;j++)for(const h of [.04,2.31]){
    const a=PI*(j/36-.5);
    bounds.push(s*(raw.L+1.3*Math.cos(a)),h,1.3*Math.sin(a));
  }
  update(0);
  const detail=[[data.bagLarge,data.bagLarge.index,movingBagIndex(121,87)],
                [data.bagSmall,data.bagSmall.index,movingBagIndex(55,41)]];
  let simplified=false;
  function tune(low){
    if(low===simplified)return false;
    simplified=low;
    for(const [g,full,small] of detail)g.setIndex(low?small:full);
    return true;
  }
  return {root,update,tune,bounds:new Float32Array(bounds),matrices,batches};
}


// materials.js
// Reference swatches originate in sorter.py. Values are linearised before PBR.
function properties(code,color,dim){
  const dark=color.r<.11,black=color.r<.019;
  switch(code){
    case 1: // aluminium extrusions, anodised brackets, end caps
      if(dark){color.multiplyScalar(1.14);return [.77,.254];}
      return [.901,.186];
    case 2: color.multiplyScalar(1.22);return [.915,.217]; // machined steel
    case 4:color.multiplyScalar(.79);return [.02,.79]; // rubber belt
    case 5:color.multiplyScalar(.86);return [0,.84];   // kraft board
    case 7:return [0,.61];   // screen and paper
    case 10:color.multiplyScalar(1.15);return [.755,.268]; // cross belt
    case 12:return [.982,.112]; // stainless rollers
    case 13:return [.63,.218];  // satin gold frame
    case 14:color.multiplyScalar(1.00);return [.942,.154]; // formed stainless
    case 15:return [.018,.322]; // flexible film
    case 0:
      if(black&&color.b<.021)return [0,.78];
      if(dark&&color.b<.083)return [.28,.389];
      if(color.r>.55&&color.b>.6){color.multiplyScalar(.909);return [.014,.43];}
      return [.105,.405];
    default:return [0,.40];
  }
}
const shapeVertex = 'vec3 transformed=position*(0.5*iSize.xyz-iSize.w)+normal*iSize.w;';
const partVaryings = [
  'varying vec3 vLocalPos;',
  'varying vec3 vMachinePos;',
  'varying vec3 vOriginalNormal;',
  'varying vec2 vLabelUV;',
  'varying vec4 vValues;'
].join('\n');
// Keep light panels fixed in a finite studio instead of infinitely far away.
// This produces a moving reflection gradient even on long, perfectly flat rails.
const localStudio=T.ShaderChunk.envmap_physical_pars_fragment.replace(
  'reflectVec = inverseTransformDirection( reflectVec, viewMatrix );',
  `reflectVec = inverseTransformDirection( reflectVec, viewMatrix );
  vec3 centre=vec3(-1.05,1.22,0.);
  vec3 pWorld=vec3(vMachinePos.x,vMachinePos.z,-vMachinePos.y)-centre;
  vec3 walls=mix(vec3(-7.25,-2.9,-6.35),vec3(7.25,5.55,6.35),step(vec3(0.),reflectVec));
  vec3 flight=abs(walls-pWorld)/max(abs(reflectVec),vec3(.0001));
  float hit=min(flight.x,min(flight.y,flight.z));
  vec3 projected=normalize(pWorld+hit*reflectVec);
  reflectVec=normalize(mix(reflectVec,projected,.76*(1.-smoothstep(.32,.8,roughness))));
  `);
const surfaceGLSL=String.raw`
uniform sampler2D tagSheet;
uniform highp sampler3D skyField;
uniform mat4 cargoInverse[4];
uniform float feedPhase,clockS;
uniform vec4 signals;
uniform float beltShift[20];
float noise12(vec2 v){
  vec3 a=fract(v.xyx*vec3(.1031,.11369,.13787));
  a+=dot(a,a.yzx+19.19);
  return fract((a.x+a.y)*a.z);
}
vec3 labelAt(vec2 st,float index){
  float k=floor(index+.5);
  vec2 tile=vec2(mod(k,6.),floor(k/6.));
  vec2 p=tile*vec2(528.,272.)+8.5+clamp(st,0.,1.)*vec2(511.,255.);
  return texture2D(tagSheet,p/vec2(3168.,2176.)).rgb;
}
float aaLine(float x,float thickness,float edge){
  return 1.-smoothstep(thickness-edge,thickness+edge,abs(x));
}
`;
const shadeParts=String.raw`
int family=int(vValues.z+.5);
float tag=vValues.w;
vec3 al=diffuseColor.rgb;
vec3 p=vLocalPos;
vec3 w=vMachinePos;
float rough=vValues.y;
float metal=vValues.x;
vec3 glow=vec3(0.);
if(family==7){
  bool screen=abs(tag-38.)<.1;
  al=labelAt(vLabelUV,screen&&signals.w>.5?42.:tag);
  if(screen){glow=al*.72;rough=.243;}else al*=.925;
}
if(family==1||family==2||family==12||family==14||family==10){
  vec2 q=abs(vOriginalNormal.z)>.65?p.xy:abs(vOriginalNormal.x)>.65?p.yz:p.xz;
  if(family==12)q=q.yx;
  vec2 a=vec2(q.x+q.y*.008,q.y);
  float visibility=1.-smoothstep(.0006,.0048,length(fwidth(a)));
  float brushed=(noise12(floor(a*vec2(10.,1560.)))-.5)*.083+
           (noise12(floor(a*vec2(22.,3220.)))-.5)*.047;
  al*=1.+brushed*visibility;
  rough+=brushed*visibility*.3;
}
if(family==4 && vOriginalNormal.z>.45){
  vec2 q=w.xy-vec2(feedPhase,0.);
  float t=abs(abs(q.y)-.218);
  float fx=max(.0004,fwidth(w.x)),fy=max(.00045,fwidth(w.y));
  al*=1.-.38*aaLine(fract(q.x*4.)-.5,.004,fx*3.);
  float stripe=aaLine(abs(q.y)-.255,.00235,fy);
  float chevron=aaLine(fract((q.x+t*.72)*3.2)-.5,.012,fx*3.2)*aaLine(t,.019,fy);
  al=mix(al,vec3(.345,.444,.514),max(stripe*.56,chevron*.49));
  al*=1.+.045*sin(q.y*2210.)*(1.-smoothstep(.0006,.003,fy));
}
if(family==10&&vOriginalNormal.z>.42){
  vec2 q=p.xy-vec2(beltShift[int(tag+.5)],0.);
  vec2 c=fract(q/vec2(.043,.039)+.5)-.5;
  float d=length(c*vec2(.93,1.04));
  float fw=clamp(length(fwidth(q))*13.,.012,.155);
  float occ=1.-smoothstep(.152-fw,.152+fw,d);
  al=mix(al,vec3(.019,.027,.036),occ)+.145*aaLine(d-.19,.026,fw);
  al*=1.-.31*smoothstep(.193,.215,abs(p.y));
  metal*=1.-.74*occ;
}
if(family==5){
  float src=noise12(floor((p.xy+p.z*vec2(.48,.87))*1570.))-.5;
  al*=1.+.158*src*(1.-smoothstep(.001,.004,length(fwidth(p))));
}
if(family==15){
  vec2 st=vLabelUV;
  vec2 uv2=mat2(.998,-.069,.069,.998)*((st-vec2(.522,.508))*vec2(1.,.725))/vec2(.435,.311)+.5;
  float seam=abs(st.x-.5);
  if(seam>.447)al*=.67+.15*smoothstep(.2,.82,cos(st.x*1460.));
  if(abs(st.y-.5)>.462)al*=.57+.15*smoothstep(.2,.82,sin(st.y*936.));
  if(abs(seam-.451)<.004||abs(st.y-.5)>.487)al*=.36;
  if(st.x>.111&&st.x<.15)al=mix(al,vec3(.81,.93,.97),.91);
  if(st.x>.159&&st.x<.169)al*=.39;
  float label=step(0.,min(uv2.x,uv2.y))*step(max(uv2.x,uv2.y),1.)*step(.35,vOriginalNormal.z);
  al=mix(al,labelAt(uv2,tag),label);
  rough=mix(.306,.65,label);
}
if(family==3)glow=al*1.35;
if(family==8)glow=vec3(1.9,.006,.018)*(.077+.92*signals.x);
if(family==9){glow=al*signals.z*(1.53+.18*sin(8.*clockS));al*=.46+.54*signals.z;}
if(family==11){al=mix(vec3(.82,.171,.01),vec3(.008,.84,.425),signals.y);glow=al*1.08;}
if(family==16){glow=al*signals.w*(1.17+.2*sin(9.*clockS));al=mix(vec3(.16,.22,.29),al,signals.w);}
if(w.x< -3.98&&w.x> -4.45&&abs(w.y)<.22&&w.z>1.051&&w.z<1.49){
  float d=abs(w.x+4.22);
  float light=signals.x*(.91*exp(-d*73.)+3.85*aaLine(d,.0032,max(.001,fwidth(w.x))))*(1.-smoothstep(.173,.197,abs(w.y)));
  glow+=light*vec3(1.,.0006,.002);
  al.gb*=1.-.81*clamp(light,0.,1.);
}
diffuseColor.rgb=al;
totalEmissiveRadiance+=glow;
`;

function configureParts(atlas,skyField){
  const uniforms={...probeUniforms(),cargoInverse:{value:Array.from({length:4},()=>new T.Matrix4())},tagSheet:{value:atlas},skyField:{value:skyField},beltShift:{value:new Float32Array(20)},
    clockS:{value:0},signals:{value:new T.Vector4()},feedPhase:{value:0}};
  const material=new T.MeshStandardMaterial({color:0xffffff,roughness:1,metalness:1});
  material.name='Industrial finishes';
  material.shadowSide=T.FrontSide;
  const depth=new T.MeshDepthMaterial({depthPacking:T.RGBADepthPacking});
  depth.onBeforeCompile=shader=>{
    shader.vertexShader='attribute vec4 iSize;\n'+shader.vertexShader.replace('#include <begin_vertex>',shapeVertex);
  };
  material.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,uniforms);
    shader.vertexShader='attribute vec4 iSize;\nattribute vec4 iSurface;\n'+partVaryings+'\n'+shader.vertexShader
      .replace('#include <begin_vertex>',shapeVertex+'\nvLocalPos=transformed;vOriginalNormal=normal;'+
        'vMachinePos=(instanceMatrix*vec4(transformed,1.)).xyz;vValues=iSurface;vLabelUV=uv;');
    shader.fragmentShader=partVaryings+'\n'+surfaceGLSL+'\n'+probeGLSL+'\n'+shader.fragmentShader
      .replace('#include <envmap_physical_pars_fragment>',localStudio)
      .replace('#include <color_fragment>','#include <color_fragment>\n'+shadeParts)
      .replace('#include <roughnessmap_fragment>','float roughnessFactor=rough;')
      .replace('#include <metalnessmap_fragment>','float metalnessFactor=metal;')
      .replace('#include <aomap_fragment>',`
        #include <aomap_fragment>
        vec3 nd=normalize(inverseTransformDirection(normal,viewMatrix));
        vec3 nPart=vec3(nd.x,-nd.z,nd.y);
        vec3 fieldUVW=(vMachinePos+vec3(5.88,2.88,.24)+.096*nPart)/vec3(9.6,5.76,3.36);
        float sky=texture(skyField,fieldUVW).r;
        float openness=mix(.39,1.,sky);
        float orientation=smoothstep(-.94,.95,nPart.z);
        float indirect=openness*(.74+.26*orientation);
        reflectedLight.indirectDiffuse*=indirect;
        reflectedLight.indirectSpecular*=mix(.225+.775*indirect,1.,.08*orientation);
        reflectedLight.directDiffuse*=.73+.27*openness;
        reflectedLight.directSpecular*=.89+.11*openness;
        if(metal>.45){
          float gloss=family==12?1.38:family==1?1.22:family==14?1.29:family==13?1.15:1.16;
          reflectedLight.indirectSpecular*=gloss;
        }
        // Longitudinal anisotropy of formed / brushed rails. Project the
        // ceiling strip in the bend's tangent frame to retain smooth highlights.
        if((family==2||family==1)&&abs(nPart.z)>.91&&tag>=128.&&vMachinePos.z>2.23){
          vec3 e=vec3(cameraPosition.x,-cameraPosition.z,cameraPosition.y);
          vec3 r=reflect(normalize(vMachinePos-e),nPart);
          vec2 curve=normalize(vec2(vMachinePos.x-clamp(vMachinePos.x,-1.74,1.74),vMachinePos.y));
          vec2 tangent=vec2(curve.y,-curve.x);
          float u=dot(tangent,r.xy);
          float across=dot(r.xy,curve);
          float k=u*.72+across*.25+vMachinePos.x*.161+vMachinePos.y*.24;
          float bright=exp(-pow(abs((k-.43)*11.),2.))+exp(-pow(abs((k+.48)*8.5),2.));
          float dark=exp(-pow(abs((k-.18)*6.2),2.))+.63*exp(-pow(abs((k+.69)*9.),2.));
          reflectedLight.indirectSpecular*=1.-.55*dark;
          reflectedLight.indirectSpecular+=vec3(.54,.56,.60)*bright;
        }
        // Near-field reflection of the moving load in the actual receiving
        // surface. Evaluate in the cargo frame so the reflection follows a tilt.
        if(family==10||family==12||family==14||family==4||family==0){
          vec3 eye=vec3(cameraPosition.x,-cameraPosition.z,cameraPosition.y);
          vec3 ray=reflect(normalize(vMachinePos-eye),nPart);
          for(int j=0;j<4;j++){
            vec3 hit=(cargoInverse[j]*vec4(vMachinePos,1.)).xyz;
            if(dot(hit,hit)>.44)continue;
            bool mailer=(j==1||j==3);
            vec3 extent=mailer?vec3(.144,.112,.049):vec3(.1565,.121,.0872);
            vec3 gap=max(abs(hit)-extent,vec3(0.));
            float g=length(gap);
            float contact=1.-.49*exp(-34.*g)-.14*exp(-10.*g);
            reflectedLight.indirectDiffuse*=contact;
            reflectedLight.indirectSpecular*=mix(.66,1.,contact);
            if(family==4||family==0)continue;
            vec3 d=normalize(mat3(cargoInverse[j])*ray);
            float timeToSurface=max(0.,-dot(hit,d));
            vec3 b=hit+d*timeToSurface;
            float blurWidth=.006+rough*.49*timeToSurface;
            float separation=length(max(abs(b)-extent*.91,vec3(0.)));
            float coverage=(1.-smoothstep(.004,.012+blurWidth,separation))*smoothstep(.002,.038,timeToSurface);
            vec3 pigment=mailer?(j==1?vec3(.018,.224,.428):vec3(.43,.58,.7)):vec3(.64,.256,.069);
            float labelArea=1.-smoothstep(.045,.087+blurWidth,length(b.xy));
            pigment=mix(pigment,vec3(.69,.74,.77),labelArea*smoothstep(.1,.42,b.z));
            reflectedLight.indirectSpecular=mix(reflectedLight.indirectSpecular,pigment*.84*openness,coverage*(.77-.31*rough));
          }
        }
        ${probeMerge}
      `);
  };
  return {material,depth,uniforms};
}


// reflect.js
// Three local reflection planes use the same assembled geometry as the main
// render. All coordinates except those on the mirror camera remain Z-up.
function probeUniforms(){
  const slots={reflectMode:{value:new T.Vector3()},reflectTag:{value:-1},
    surfaces:{value:Array.from({length:3},()=>new T.Vector4())},
    projections:{value:Array.from({length:3},()=>new T.Matrix4())}};
  for(let i=0;i<3;i++)slots['mirror'+i]={value:null};
  return slots;
}
const probeGLSL=`
uniform vec4 surfaces[3];
uniform mat4 projections[3];
uniform sampler2D mirror0,mirror1,mirror2;
uniform vec3 reflectMode;
uniform float reflectTag;
vec3 layerReflection(sampler2D tex,mat4 vp,vec3 pos,vec3 incident,float amount,float lod,float tone){
  vec4 clip=vp*vec4(pos,1.);
  if(clip.w<.00001)return incident;
  vec2 coord=clip.xy/clip.w*.5+.5;
  vec2 edge=min(coord,1.-coord);
  float fade=smoothstep(.0,.045,min(edge.x,edge.y));
  vec4 detail=textureLod(tex,coord,lod);
  vec4 soft=textureLod(tex,coord,lod+1.36);
  vec4 sampleValue=mix(detail,soft,.395);
  vec3 surface=sampleValue.rgb/max(sampleValue.a,.013);
  return mix(incident,surface*tone,clamp(amount*sampleValue.a*fade,0.,.92));
}
`;
const probeMerge=`
  if(family==14 || family==10 || (family==2 && vMachinePos.z>2.26)){
    vec4 pos=vec4(vMachinePos,1.);
    vec3 energy=reflectedLight.indirectSpecular;
    if(family==14 && reflectMode.x>0. && abs(dot(pos,surfaces[0]))<.0017 && dot(nPart,surfaces[0].xyz)>.986){
      energy=layerReflection(mirror0,projections[0],vMachinePos,energy,reflectMode.x,1.87,.82);
    }
    if(family==10 && reflectMode.y>0. && abs(tag-reflectTag)<.1 && dot(nPart,surfaces[1].xyz)>.978){
      energy=layerReflection(mirror1,projections[1],vMachinePos,energy,reflectMode.y*metal,2.19,.71);
    }
    if(family==2 && reflectMode.z>0. && abs(dot(pos,surfaces[2]))<.015 && dot(nPart,surfaces[2].xyz)>.96){
      energy=layerReflection(mirror2,projections[2],vMachinePos,energy,reflectMode.z,1.36,.89);
    }
    if(family==14 && reflectMode.z>0. && abs(dot(pos,surfaces[2]))<.0016 && dot(nPart,surfaces[2].xyz)>.979){
      energy=layerReflection(mirror2,projections[2],vMachinePos,energy,reflectMode.z,1.55,.84);
    }
    reflectedLight.indirectSpecular=energy;
  }
`;
function addLocalReflections(scene,camera,floor,machine,surfaces,compact){
  const u=surfaces.uniforms;
  const camera2=new T.PerspectiveCamera();
  const outputs=Array.from({length:3},(_,i)=>{
    const t=new T.WebGLRenderTarget(4,4,{type:T.UnsignedByteType,depthBuffer:true});
    t.texture.generateMipmaps=true;t.texture.minFilter=T.LinearMipmapLinearFilter;
    u['mirror'+i].value=t.texture;return t;
  });
  const clipPlane={value:new T.Vector4()};
  const capture=new T.ShaderMaterial({
    uniforms:{clipPlane,tagSheet:u.tagSheet,signals:u.signals,clockS:u.clockS,beltShift:u.beltShift,feedPhase:u.feedPhase},
    vertexShader:`
      attribute vec4 iSize,iSurface;
      varying vec3 vPigment,vPartNormal;
      `+partVaryings+`
      void main(){
        `+shapeVertex+`
        vec4 p=instanceMatrix*vec4(transformed,1.);
        vMachinePos=p.xyz;
        vValues=iSurface;vLocalPos=transformed;vLabelUV=uv;
        vOriginalNormal=normal;
        vPigment=instanceColor;
        vPartNormal=mat3(instanceMatrix)*normal;
        gl_Position=projectionMatrix*modelViewMatrix*p;
      }
    `,
    fragmentShader:`
      varying vec3 vPigment,vPartNormal;
      uniform vec4 clipPlane;
      `+partVaryings+surfaceGLSL+`
      void main(){
        if(dot(clipPlane,vec4(vMachinePos,1.))<.001)discard;
        vec3 totalEmissiveRadiance=vec3(0.);
        vec4 diffuseColor=vec4(vPigment,1.);
        `+shadeParts+`
        vec3 n=normalize(vPartNormal);
        vec3 lit=diffuseColor.rgb*(.48+.37*max(n.z,0.)+.51*max(dot(n,normalize(vec3(-1.,-1.,1.4))),0.));
        lit+=metal*(.045+.132*max(n.z,0.));
        gl_FragColor=vec4(lit+totalEmissiveRadiance,1.);
      }
    `
  });
  const src=new T.Vector3(),dir=new T.Vector3(),normal=new T.Vector3(),temp=new T.Vector3(),centre=new T.Vector3(),axis=new T.Vector3();
  const background=scene.background;
  function project(renderer,i,weight){
    const plane=u.surfaces.value[i];
    const distance=src.x*plane.x+src.y*plane.y+src.z*plane.z+plane.w;
    if(distance<.005||weight<=0.)return;
    normal.set(plane.x,plane.z,-plane.y);
    camera2.copy(camera);
    camera2.position.addScaledVector(normal,-2*distance);
    camera2.up.copy(camera.up).reflect(normal);
    camera.getWorldDirection(dir);dir.reflect(normal);
    camera2.lookAt(temp.copy(camera2.position).add(dir));camera2.updateMatrixWorld();
    u.projections.value[i].multiplyMatrices(camera2.projectionMatrix,camera2.matrixWorldInverse).multiply(machine.root.matrixWorld);
    u.reflectMode.value.setComponent(i,weight*ease(distance,.008,.053));
    clipPlane.value.copy(plane);
    renderer.setRenderTarget(outputs[i]);renderer.render(scene,camera2);
  }
  function resize(w,h,level){
    const res=compact?600:level>2?1248:858;
    const scale=Math.min(1,res/Math.max(w,h));
    for(let i=0;i<3;i++){
      const k=i===0?1:.84;
      if(level<2||(compact&&level===2&&i>0))continue;
      outputs[i].setSize(Math.max(64,Math.round(w*scale*k)),Math.max(64,Math.round(h*scale*k)));
    }
  }
  function draw(renderer,level){
    u.reflectMode.value.set(0,0,0);
    if(level<2||camera.position.y<.045)return;
    const time=u.clockS.value,idx=time<9?0:time<16.55?10:time<19?4:3;
    src.set(camera.position.x,-camera.position.z,camera.position.y);
    const side=src.y>0?1:-1,sy=side*Math.sin(.396),cz=Math.cos(.396);
    u.surfaces.value[0].set(0,sy,cz,-(sy*1.516*side+cz*1.882+.009));
    const carrier=machine.matrices[2+2*idx];
    centre.setFromMatrixPosition(carrier);
    u.surfaces.value[1].set(0,0,1,-centre.z);
    u.reflectTag.value=idx;
    axis.setFromMatrixColumn(carrier,1);
    const sideSign=axis.dot(temp.subVectors(src,centre))>0?1:-1;
    axis.multiplyScalar(sideSign);
    u.surfaces.value[2].set(axis.x,axis.y,0,-axis.dot(centre)+.219);
    const m=machine.root.matrixWorld;
    temp.set(.354,0,.046).applyMatrix4(carrier).applyMatrix4(m).project(camera);
    const inFrustum=temp.z<1&&Math.max(Math.abs(temp.x),Math.abs(temp.y))<1.37;
    const pausedShadow=renderer.shadowMap.needsUpdate;
    renderer.shadowMap.needsUpdate=false;
    const previousVisibility=floor.plane.visible;
    floor.plane.visible=false;scene.background=null;scene.overrideMaterial=capture;
    renderer.setClearColor(0x000000,0);
    const close=1.-ease(src.distanceTo(centre),6.,14.);
    const changeover=(1.-ease(Math.abs(time-9),0.,.35))+(1.-ease(Math.abs(time-16.55),0.,.35))+
       (1.-ease(Math.abs(time-19.),0.,.35));
    const strength=(1.-changeover)*(.4+.6*close);
    if(Math.abs(src.y)>1.48||src.z>1.84)project(renderer,0,.616*ease(Math.abs(src.y),.01,.65));
    if(inFrustum&&(!compact||level===3)){
      project(renderer,1,.67*strength);
      if(close>.35)project(renderer,2,.685*strength*ease(close,.35,.9));
    }
    if((!inFrustum||close<=.35)&&src.z>2.27&&(!compact||level===3)){
      u.surfaces.value[2].set(0,0,1,-2.267);
      project(renderer,2,.75*(inFrustum?1.-ease(close,.06,.35):1.));
    }
    scene.overrideMaterial=null;scene.background=background;
    floor.plane.visible=previousVisibility;
    renderer.shadowMap.needsUpdate=pausedShadow;
  }
  return {draw,resize};
}


// studio.js
// Decode a local, scene-linear RGBE map. PMREM convolves it for GGX reflections.
async function setEnvironment(renderer,scene,small){
  const raw=await inflate(window.STUDIO_RGBE);
  window.STUDIO_RGBE=null;
  const stride=small?2:1,w=2048/stride,h=w/2;
  const half=new Uint16Array(w*h*4),lut=new Uint16Array(256*256);
  for(let e=100;e<=145;e++)for(let k=0;k<256;k++){
    lut[e*256+k]=T.DataUtils.toHalfFloat(Math.min(65504,Math.pow(2,e-128)*k/255));
  }
  for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i+=4){
    const j=(2048*y+x)*4*stride,base=raw[j+3]<<8;
    half[i]=lut[base+raw[j]];half[i+1]=lut[base+raw[j+1]];half[i+2]=lut[base+raw[j+2]];half[i+3]=15360;
  }
  const map=new T.DataTexture(half,w,h,T.RGBAFormat,T.HalfFloatType);
  map.mapping=T.EquirectangularReflectionMapping;map.minFilter=T.LinearFilter;map.magFilter=T.LinearFilter;
  map.colorSpace=T.LinearSRGBColorSpace;map.needsUpdate=true;
  const gen=new T.PMREMGenerator(renderer);
  const radiance=gen.fromEquirectangular(map);
  scene.environment=radiance.texture;scene.environmentIntensity=.659;
  gen.dispose();map.dispose();
  return radiance;
}
function addLights(scene,renderer,compact){
  function lamp(color,power,x,y,z){
    const l=new T.DirectionalLight(color,power);
    l.target.position.set(-1.08,1.0,0);
    l.position.set(x-1.08,y+1,z);
    scene.add(l,l.target);return l;
  }
  const key=lamp(0xfff3e5,2.03,-4.1,8.3,4.9);
  const fill=lamp(0xe2f1ff,.588,4.8,3.5,5.);
  const rim=lamp(0xe3efff,1.62,2.3,4.6,-6.8);
  scene.add(new T.HemisphereLight(0xf8fbff,0xc4cfe2,.21));
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.autoUpdate=false;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  key.castShadow=true;
  const size=compact?1536:3072;
  key.shadow.mapSize.set(size,size);
  Object.assign(key.shadow.camera,{left:-5.35,right:5.35,top:5.45,bottom:-5.45,near:2.7,far:17.5});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias=-.000137;key.shadow.normalBias=compact?.0048:.00215;
  key.shadow.radius=4.4;key.shadow.blurSamples=11;key.shadow.intensity=.9;
  renderer.shadowMap.needsUpdate=true;
  return {key,fill,rim};
}
// Small contact field derived from the positions of the original levelling feet.
function footOcclusion(rows) {
  const width=1280,height=720,px=width/11.2;
  const img=new Uint8Array(width*height);
  for(let i=0;i<rows.length;i+=20){
    if(rows[i+18]!==0||rows[i+3]>.027||rows[i]<8)continue;
    const rad=rows[i+10]*.5;
    const cx=(rows[i+1]+6.8)*px,cy=(-rows[i+2]+3.15)*px;
    for(let y=Math.floor(cy-45);y<cy+45;y++)for(let x=Math.floor(cx-45);x<cx+45;x++){
      const k=x+y*width,d=Math.max(0,Math.hypot(x+.5-cx,y+.5-cy)/px-rad*.89);
      const dark=.49*Math.exp(-d*64)+.32*Math.exp(-d*11)+.18*Math.exp(-d*5);
      img[k]=Math.max(img[k],Math.round(dark*255));
    }
  }
  const tex=new T.DataTexture(img,width,height,T.RedFormat);
  tex.magFilter=T.LinearFilter;tex.minFilter=T.LinearMipmapLinearFilter;tex.generateMipmaps=true;tex.needsUpdate=true;
  return tex;
}
function ground(scene,rows){
  const reflector=new T.WebGLRenderTarget(512,320,{type:T.UnsignedByteType,depthBuffer:true});
  reflector.texture.generateMipmaps=true;reflector.texture.minFilter=T.LinearMipmapLinearFilter;
  const coords={value:new T.Matrix4()};
  const foot=footOcclusion(rows),enabled={value:0},resolution={value:new T.Vector2(1,1)};
  const silhouette={value:null};
  const floor=new T.ShadowMaterial({transparent:false,depthWrite:true});
  floor.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,{silhouette,reflectionMap:{value:reflector.texture},floorAO:{value:foot},refVP:coords,showReflect:enabled,renderSize:resolution});
    shader.vertexShader='varying vec3 vFloor;\n'+shader.vertexShader.replace('#include <project_vertex>',
      '#include <project_vertex>\nvFloor=(modelMatrix*vec4(transformed,1.)).xyz;');
    shader.fragmentShader=`
      varying vec3 vFloor;
      uniform sampler2D reflectionMap,floorAO,silhouette;
      uniform float showReflect;
      uniform mat4 refVP;
      uniform vec2 renderSize;
      float zone(vec2 p,vec2 bounds,float slope) {
        vec2 d=max(abs(p)-bounds,vec2(0.));return exp(-dot(d,d)*slope);
      }
    `+shader.fragmentShader.replace(/gl_FragColor = vec4\( color, opacity[^;]+;/,`
      vec2 p=vFloor.xz;
      vec2 uv=gl_FragCoord.xy/renderSize;
      float distFade=(1.-smoothstep(5.2,15.,length(p+vec2(1.1,0.))))*smoothstep(.004,.145,cameraPosition.y);
      float machine=zone(p,vec2(2.1,1.46),.84);
      float rack=zone(vec2(p.x,abs(p.y)-1.92),vec2(1.63,.207),7.);
      float cabin=zone(p+vec2(4.72,.85),vec2(.69,.28),9.);
      float lineAO=zone(p+vec2(4.24,0.),vec2(1.,.214),1.48);
      float ring=abs(length(vec2(max(abs(p.x)-1.74,0.),p.y))-.57);
      float contact=texture2D(floorAO,(p+vec2(6.8,3.15))/vec2(11.2,6.3)).r;
      float AO=(1.-.31*machine)*(1.-.29*rack)*(1.-.26*lineAO)*(1.-.48*cabin)*
               (1.-.45*exp(-ring*ring*77.))*(1.-.85*contact);
      vec2 st=vec2((p.x+8.3)/14.4,.5-p.y/9.);
      vec2 duv=vec2(.0082,.0131);
      float soft=textureLod(silhouette,st,3.65).r*.27;
      soft+=textureLod(silhouette,st+duv,3.84).r*.145;
      soft+=textureLod(silhouette,st-duv,3.84).r*.145;
      soft+=textureLod(silhouette,st+duv*vec2(-1.,1.),3.84).r*.145;
      soft+=textureLod(silhouette,st+duv*vec2(1.,-1.),3.84).r*.145;
      soft+=textureLod(silhouette,st,4.85).r*.15;
      float occluded=mix(soft,textureLod(silhouette,st,2.25).r,.12);
      vec3 air=vec3(.841,.876,.913);
      float sweep=uv.y*.130+.042*exp(-3.*dot(uv-.48,uv-.48));
      vec3 neutral=vec3(.697,.734,.787)+sweep;
      vec3 result=neutral*AO*(1.-occluded*.35);
      if(showReflect>.001){
        vec4 rp=refVP*vec4(vFloor,1.);
        vec2 ru=rp.xy/rp.w*.5+.5;
        vec4 refl=textureLod(reflectionMap,ru,3.2)*.70+textureLod(reflectionMap,ru,4.9)*.30;
        result=mix(result,refl.rgb/max(.005,refl.a),showReflect*.16*refl.a);
      }
      gl_FragColor=vec4(mix(air,result,distFade),1.);
    `);
  };
  const plane=new T.Mesh(new T.PlaneGeometry(160,160),floor);
  plane.name='Studio · ground';plane.rotation.x=-PI/2;plane.position.y=-.0018;
  plane.receiveShadow=true;plane.renderOrder=5;scene.add(plane);
  const below=new T.PerspectiveCamera();
  const direction=new T.Vector3(),point=new T.Vector3();
  const backdrop=new T.Color(.841,.876,.913);
  scene.background=backdrop;
  function reflection(renderer,camera,reflect,updateMap){
    const y=camera.position.y;
    plane.visible=y>0;
    enabled.value=reflect&&y>.04?ease(y,.04,.45):0;
    if(!enabled.value||!updateMap)return;
    plane.visible=false;
    below.copy(camera);
    below.position.y=-y;
    below.up.set(0,-1,0);
    camera.getWorldDirection(direction);direction.y*=-1;
    below.lookAt(point.copy(below.position).add(direction));below.updateMatrixWorld();
    coords.value.multiplyMatrices(below.projectionMatrix,below.matrixWorldInverse);
    scene.background=null;
    renderer.setRenderTarget(reflector);renderer.setClearColor(0x000000,0);
    renderer.render(scene,below);
    scene.background=backdrop;
    plane.visible=true;
  }
  return {plane,reflection,silhouette,resize(w,h,reflect){
    resolution.value.set(w,h);
    if(reflect)reflector.setSize(Math.max(192,Math.round(w*.43)),Math.max(128,Math.round(h*.43)));
  }};
}

// Depth-aware AO and output transform. No bloom, defocus or temporal trails.
const passVertex=`
varying vec2 tex;
void main(){tex=uv;gl_Position=vec4(position.xy,0.,1.);}
`;
const depthMath=`
varying vec2 tex;
uniform sampler2D depthMap;
uniform vec2 nearFar,screenStep,proj;
float depthAt(vec2 q){
  float d=texture2D(depthMap,q).r;
  return (nearFar.x*nearFar.y)/(nearFar.y+d*(nearFar.x-nearFar.y));
}
vec3 posAt(vec2 q){
  float z=depthAt(q);return vec3((q*2.-1.)*z*proj,-z);
}
`;
const gatherAO=depthMath+`
uniform int taps;
void main(){
  vec3 p=posAt(tex);float z=-p.z;
  if(z>68.){gl_FragColor=vec4(1.);return;}
  vec3 pa=posAt(tex+vec2(screenStep.x,0.))-p,pb=p-posAt(tex-vec2(screenStep.x,0.));
  vec3 qa=posAt(tex+vec2(0.,screenStep.y))-p,qb=p-posAt(tex-vec2(0.,screenStep.y));
  vec3 n=normalize(cross(abs(pa.z)<abs(pb.z)?pa:pb,abs(qa.z)<abs(qb.z)?qa:qb));
  float a=6.2831853*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  vec2 dir=vec2(cos(a),sin(a));
  float radius=min(.284,z*.186);
  float occ=0.;
  for(int i=0;i<24;i++){
    if(i>=taps)break;
    float t=(float(i)+.4)/float(taps);
    dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
    vec2 pt=tex+dir*(t*t*radius+.006)/(2.*z*proj);
    vec3 v=posAt(pt)-p;
    float sq=dot(v,v);
    float c=(dot(n,v)-max(.00057,.00029*z))*inversesqrt(sq+.00000021);
    occ+=max(0.,c-.058)/(1.+sq*48.);
  }
  float ao=clamp(exp(-6.18*occ/float(taps)),.236,1.);
  gl_FragColor=vec4(ao,ao,ao,1.);
}
`;
const displayFragment=depthMath+`
uniform sampler2D occlusion,beauty;
uniform vec2 aoStep;
uniform float exposure,aoStrength,aaMix;
vec3 tonemap(vec3 c){
  c=max(vec3(0.),c*exposure);
  // Luminance-preserving highlight shoulder and a gentle toe.
  float p=max(max(c.r,c.b),c.g);
  float edge=.635;
  float shoulder=1.-edge;
  float s=1.-shoulder*shoulder/(max(0.,p-edge)+shoulder);
  if(p>edge){
    c*=s/p;
    c=mix(c,vec3(s),1.-1./(1.+.112*(p-s)));
  }
  return max(vec3(0.),(c-.184)*1.045+.182);
}
void main(){
  vec3 rgb=texture2D(beauty,tex).rgb;
  float z=depthAt(tex);
  float a=0.,sum=0.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    vec2 p=tex+vec2(float(i),float(j))*aoStep;
    float d=abs(depthAt(p)-z);
    float k=1./(1.+d*130.+.33*float(i*i+j*j));
    a+=texture2D(occlusion,p).r*k;
    sum+=k;
  }
  float ao=mix(1.,a/sum,aoStrength);
  if(aaMix>0.){
    vec3 left=texture2D(beauty,tex-vec2(screenStep.x,0.)).rgb;
    vec3 right=texture2D(beauty,tex+vec2(screenStep.x,0.)).rgb;
    vec3 up=texture2D(beauty,tex+vec2(0.,screenStep.y)).rgb;
    vec3 down=texture2D(beauty,tex-vec2(0.,screenStep.y)).rgb;
    vec3 lum=vec3(.299,.587,.114);
    vec2 edge=vec2(dot(up-down,lum),dot(left-right,lum));
    float weight=smoothstep(.08,.46,length(edge));
    vec2 delta=normalize(edge+vec2(.00001))*screenStep*.67;
    vec3 aa=(texture2D(beauty,tex+delta).rgb+texture2D(beauty,tex-delta).rgb)*.5;
    rgb=mix(rgb,aa,aaMix*weight);
  }
  vec3 c=tonemap(rgb*ao);
  gl_FragColor=vec4(c,1.);
  #include <colorspace_fragment>
  float noise=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  gl_FragColor.rgb+=(noise-.5)*.0027;
}
`;
function painter(renderer,scene,camera,floor,compact,key,mirrors){
  const gl=renderer.getContext();
  const hdr=renderer.extensions.has('EXT_color_buffer_float')||renderer.extensions.has('EXT_color_buffer_half_float');
  const maxSamples=gl.getInternalformatParameter(gl.RENDERBUFFER,hdr?gl.RGBA16F:gl.RGBA8,gl.SAMPLES);
  const samples=maxSamples?.length?Math.min(4,maxSamples[0]):0;
  const target=new T.WebGLRenderTarget(1,1,{type:hdr?T.HalfFloatType:T.UnsignedByteType,
    depthTexture:new T.DepthTexture(1,1,T.UnsignedIntType),samples,depthBuffer:true});
  const ao=new T.WebGLRenderTarget(1,1,{depthBuffer:false,type:T.UnsignedByteType});
  const u={
    depthMap:{value:target.depthTexture},beauty:{value:target.texture},occlusion:{value:ao.texture},
    nearFar:{value:new T.Vector2()},proj:{value:new T.Vector2()},screenStep:{value:new T.Vector2()},
    aoStep:{value:new T.Vector2()},taps:{value:20},exposure:{value:1.01},aoStrength:{value:.96},aaMix:{value:0}
  };
  const pass=fragmentShader=>new T.ShaderMaterial({depthTest:false,depthWrite:false,uniforms:u,
    vertexShader:passVertex,fragmentShader,toneMapped:false});
  const gather=pass(gatherAO),output=pass(displayFragment);
  // Project the real light depth texture into an orthographic ground mask.
  // World-space mip filtering simulates a broad studio diffuser, so floor
  // shadows remain soft as the observer zooms or orbits.
  const shadowFloor=new T.WebGLRenderTarget(compact?512:1024,compact?320:640,{depthBuffer:false});
  shadowFloor.texture.generateMipmaps=true;
  shadowFloor.texture.minFilter=T.LinearMipmapLinearFilter;
  floor.silhouette.value=shadowFloor.texture;
  const mapUniforms={depthFromSun:{value:null},sunMatrix:{value:key.shadow.matrix}};
  const sunProjection=new T.ShaderMaterial({uniforms:mapUniforms,depthTest:false,depthWrite:false,
    vertexShader:passVertex,fragmentShader:`
      #include <packing>
      varying vec2 tex;
      uniform sampler2D depthFromSun;
      uniform mat4 sunMatrix;
      void main(){
        vec4 c=sunMatrix*vec4(tex.x*14.4-8.3,.001,(.5-tex.y)*9.,1.);
        float depth=unpackRGBAToDepth(texture2D(depthFromSun,c.xy));
        float inside=step(max(abs(c.x-.5),abs(c.y-.5)),.499);
        float h=max(0.,c.z-depth)*14.8;
        float occ=inside*smoothstep(.002,.017,h);
        gl_FragColor=vec4(occ,occ,occ,1.);
      }`});
  let groundReady=false;
  const quad=new T.Mesh(new T.PlaneGeometry(2,2),gather);quad.frustumCulled=false;
  const ortho=new T.OrthographicCamera(-1,1,1,-1,0,1);
  let reflections=true,level=-1,counter=0;
  function setSize(width,height,quality){
    level=quality;
    const device=Math.min(2.6,window.devicePixelRatio||1);
    const pixelBudget=compact?[.39,.76,1.02,1.67]:[.8,1.5,2.65,4.35];
    const cap=compact?[1.04,1.39,1.72,2.3]:[.76,.99,1.28,1.94];
    const scale=Math.min(Math.max(device,compact?1:quality===3?1.83:1.22),cap[quality],
      Math.sqrt(pixelBudget[quality]*1e6/Math.max(1,width*height)),gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)/Math.max(width,height));
    const w=Math.max(2,Math.round(width*scale)),h=Math.max(2,Math.round(height*scale));
    const ss=quality===0?0:samples;
    if(target.samples!==ss){target.dispose();target.samples=ss;}
    target.setSize(w,h);
    renderer.setSize(w,h,false);
    const ratio=[.40,.52,.68,.88][quality];
    ao.setSize(Math.round(w*ratio),Math.round(h*ratio));
    u.screenStep.value.set(1/w,1/h);
    u.aoStep.value.set(1/ao.width,1/ao.height);
    u.taps.value=[8,12,18,24][quality];
    u.aaMix.value=target.samples?0:.65;
    reflections=quality>=2;
    floor.resize(w,h,reflections);mirrors.resize(w,h,level);
    counter=0;
  }
  function draw(moved,changed){
    counter++;
    camera.updateMatrixWorld();
    const p=camera.projectionMatrix.elements;
    u.proj.value.set(1/p[0],1/p[5]);
    u.nearFar.value.set(camera.near,camera.far);
    mirrors.draw(renderer,level);
    renderer.shadowMap.needsUpdate=changed||counter===1;
    floor.reflection(renderer,camera,reflections,moved||counter%2===1);
    const projectShadows=()=>{
      mapUniforms.depthFromSun.value=key.shadow.map.texture;
      renderer.setRenderTarget(shadowFloor);quad.material=sunProjection;renderer.render(quad,ortho);
      groundReady=true;
    };
    if(key.shadow.map&&(changed||counter===1||!groundReady))projectShadows();
    renderer.setRenderTarget(target);renderer.render(scene,camera);
    if(!groundReady&&key.shadow.map){projectShadows();renderer.setRenderTarget(target);renderer.render(scene,camera);}
    renderer.setRenderTarget(ao);quad.material=gather;renderer.render(quad,ortho);
    renderer.setRenderTarget(null);quad.material=output;renderer.render(quad,ortho);
  }
  return {draw,setSize,u,get level(){return level},target,ao};
}


// app.js
const $=id=>document.getElementById(id);
const stage=$('stage'),canvas=$('model'),topLine=$('top'),dock=$('dock');
const play=$('play'),speed=$('speed'),seek=$('position');
const compact=matchMedia('(pointer:coarse)').matches||Math.min(innerWidth,innerHeight)<580;
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
function timeCode(sec){
  const s=Math.floor(sec+.00001);
  return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');
}
// A compact support set for keeping the whole assembly in frame during free orbit.
function silhouette(points) {
  const extreme=new Set();
  for(let x=-4;x<=4;x++)for(let y=-4;y<=4;y++)for(let z=-4;z<=4;z++){
    if(Math.max(Math.abs(x),Math.abs(y),Math.abs(z))!==4)continue;
    let best=-Infinity,k=0;
    for(let i=0;i<points.length;i+=3){
      const v=points[i]*x+points[i+1]*y+points[i+2]*z;
      if(v>best){best=v;k=i;}
    }
    extreme.add(k);
  }
  const hull=[];
  for(const i of extreme)hull.push(points[i],points[i+1],points[i+2]);
  return new Float32Array(hull);
}
function defaultFrame(points,aspect,w,h,orbitDir) {
  const isPortrait=w<h,short=h<591&&w>h;
  const a=orbitDir?Math.atan2(orbitDir.x,orbitDir.z):(isPortrait?(-39-clamp((1-aspect)*58,6,39)):-32.5)*PI/180;
  const e=orbitDir?Math.asin(clamp(orbitDir.y,-1,1)):(isPortrait?35.5:short?21.5:24.5)*PI/180;
  const fov=isPortrait?33:23.5;
  const q=Math.tan(fov*PI/360),sx=q*aspect;
  const dir=new T.Vector3(Math.sin(a)*Math.cos(e),Math.sin(e),Math.cos(a)*Math.cos(e));
  const x=new T.Vector3(Math.cos(a),0,-Math.sin(a));
  const y=dir.clone().cross(x);
  const pivot=new T.Vector3(-1.12,1.08,0);
  const arr=new Float32Array(points.length);
  for(let i=0;i<points.length;i+=3){
    const r=points[i]-pivot.x,s=points[i+1]-pivot.y,t=points[i+2]-pivot.z;
    arr[i]=x.x*r+x.z*t;arr[i+1]=y.x*r+y.y*s+y.z*t;arr[i+2]=dir.x*r+dir.y*s+dir.z*t;
  }
  const topMargin=topLine.getBoundingClientRect().bottom+Math.max(4,h*.014);
  const bottom=dock.getBoundingClientRect().top-Math.max(10,h*.029);
  const yCenter=1-(topMargin+bottom)/h;
  const halfY=clamp((bottom-topMargin)/h,.30,.91);
  const halfX=isPortrait?.926:.885;
  let d=isPortrait?19:13,dx=0,dy=0;
  for(let n=0;n<14;n++){
    let left=9,right=-9,low=9,high=-9;
    for(let i=0;i<arr.length;i+=3){
      const z=1/(d-arr[i+2]);
      const u=(arr[i]-dx)*z/sx,v=(arr[i+1]-dy)*z/q;
      left=Math.min(left,u);right=Math.max(right,u);
      low=Math.min(low,v);high=Math.max(high,v);
    }
    dx+=(.5*(right+left))*sx*(d-1.3);
    dy+=(.5*(high+low)-yCenter)*q*(d-1.3);
    d+=(Math.max(.5*(right-left)/halfX,.5*(high-low)/halfY)-1)*(d-2.6);
    d=Math.max(6,d);
  }
  pivot.addScaledVector(x,dx).addScaledVector(y,dy);
  return {position:pivot.clone().addScaledVector(dir,d),target:pivot,distance:d,fov};
}
async function launch(){
  if(!T||!window.SORTER_DATA||!window.STUDIO_RGBE)throw Error('请将发布目录内的文件保存在一起，再打开 index.html。');
  if(!window.DecompressionStream)throw Error('此浏览器缺少数据解压支持，请使用新版 Edge、Chrome、Safari 或 Firefox。');
  const raw=window.SORTER_DATA;
  const gl=canvas.getContext('webgl2',{antialias:false,alpha:false,powerPreference:compact?'default':'high-performance',preserveDrawingBuffer:false});
  if(!gl)throw Error('浏览器无法启动 WebGL 2。请启用硬件加速，或换用支持 WebGL 2 的浏览器。');
  const renderer=new T.WebGLRenderer({canvas,context:gl,antialias:false,alpha:false});
  renderer.outputColorSpace=T.SRGBColorSpace;
  renderer.toneMapping=T.NoToneMapping;
  renderer.setPixelRatio(1);
  renderer.debug.onShaderError=(ctx,program,vs,fs)=>{
    const detail=[ctx.getProgramInfoLog(program),ctx.getShaderInfoLog(vs),ctx.getShaderInfoLog(fs)].join('\n');
    console.error(detail);throw Error('显卡着色程序未能编译，请检查浏览器的图形加速功能。');
  };
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(23.5,1,.06,160);
  const [data]=await Promise.all([decodeModel(raw),setEnvironment(renderer,scene,compact)]);
  const finishes=configureParts(data.atlas,data.skyField);
  const machine=buildMachine(raw,data,finishes,compact);
  const hull=silhouette(machine.bounds),heading=new T.Vector3();
  scene.add(machine.root);
  const lights=addLights(scene,renderer,compact);
  const floor=ground(scene,data.rows);
  const mirrors=addLocalReflections(scene,camera,floor,machine,finishes,compact);
  const paint=painter(renderer,scene,camera,floor,compact,lights.key,mirrors);
  const controls=new T.OrbitControls(camera,canvas);
  controls.enableDamping=true;controls.dampingFactor=.102;
  controls.minDistance=.44;controls.maxPolarAngle=PI-.015;
  controls.minPolarAngle=.009;controls.enablePan=true;
  controls.zoomSpeed=.94;controls.rotateSpeed=.67;controls.panSpeed=.89;
  controls.zoomToCursor=true;controls.screenSpacePanning=true;
  controls.touches.ONE=T.TOUCH.ROTATE;controls.touches.TWO=T.TOUCH.DOLLY_PAN;
  const duration=raw.duration;
  seek.max=String(duration);$('total').textContent=timeCode(duration);
  dock.hidden=false;
  let playing=false,time=0,rate=1,previous=0,frame=0,scrub=false,wasRunning=false;
  let requestDraw=true,animatePose=true,dragging=false,settle=0,home,reset=null,w,h;
  let level=compact?((navigator.deviceMemory||4)<=2?0:1):2,isHome=true,fullView=true,streak=0,avg=16.67,activeFor=0;
  const limitA=new T.Vector3(-5.47,-.65,-2.85),limitB=new T.Vector3(3.19,3.35,2.85);
  function trigger(){
    requestDraw=true;
    if(!frame&&!document.hidden)frame=requestAnimationFrame(loop);
  }
  function regularMotion(){
    settle=performance.now()+310;
    trigger();
  }
  function setTime(t){
    time=clamp(t,0,duration);animatePose=true;
    seek.value=String(time);seek.style.setProperty('--percent',(100*time/duration)+'%');
    seek.setAttribute('aria-valuetext',time.toFixed(1)+' 秒');$('now').textContent=timeCode(time);
  }
  function showButton(){
    const done=time>=duration-.00001;
    const text=playing?'暂停':done?'重播':time>0?'继续':'启动';
    play.dataset.state=playing?'playing':done?'done':'ready';
    $('play-label').textContent=text;
    play.setAttribute('aria-label',text);
  }
  function toggle(){
    if(time>=duration&&!playing)setTime(0);
    playing=!playing;previous=performance.now();showButton();regularMotion();
  }
  function cancelReset(){
    if(reset){controls.enabled=true;reset=null;}
  }
  function flushDamping(){
    controls.enableDamping=false;controls.update();controls.enableDamping=true;
  }
  function restore(instant=false){
    cancelReset();flushDamping();
    isHome=true;fullView=true;
    if(instant||reducedMotion){
      camera.position.copy(home.position);controls.target.copy(home.target);controls.update();trigger();return;
    }
    const from=new T.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    const to=new T.Spherical().setFromVector3(home.position.clone().sub(home.target));
    const rot=Math.atan2(Math.sin(to.theta-from.theta),Math.cos(to.theta-from.theta));
    reset={from,to,rot,origin:controls.target.clone(),start:performance.now()};
    regularMotion();
  }
  function resize(){
    const rw=stage.clientWidth,rh=stage.clientHeight;
    if(!rw||!rh)return;
    cancelReset();
    const previousDistance=home?.distance||0;
    w=rw;h=rh;camera.aspect=w/h;
    const exploring=stage.classList.contains('explore');
    if(exploring)stage.classList.remove('explore');
    home=defaultFrame(hull,w/h,w,h);
    if(exploring)stage.classList.add('explore');
    camera.fov=home.fov;camera.updateProjectionMatrix();
    controls.maxDistance=Math.max(48,home.distance*2.45);
    if(isHome||!previousDistance)restore(true);
    else if(fullView){frameOrbit();controls.update();}
    else {camera.position.sub(controls.target).multiplyScalar(home.distance/previousDistance).add(controls.target);controls.update();}
    paint.setSize(w,h,level);regularMotion();
  }
  function frameOrbit(){
    heading.subVectors(camera.position,controls.target).normalize();
    const fitted=defaultFrame(hull,w/h,w,h,heading);
    if(fitted.position.distanceToSquared(camera.position)>1.e-12){
      camera.position.copy(fitted.position);controls.target.copy(fitted.target);
      camera.lookAt(controls.target);requestDraw=true;
    }
  }
  function animateReset(now){
    const f=clamp((now-reset.start)/500,0,1),r=f**3*(10+f*(6*f-15));
    const {from,to,rot,origin}=reset;
    controls.target.copy(origin).lerp(home.target,r);
    camera.position.setFromSphericalCoords(
      from.radius+(to.radius-from.radius)*r,from.phi+(to.phi-from.phi)*r,from.theta+rot*r
    ).add(controls.target);
    controls.update();
    requestDraw=true;
    if(f===1){reset=null;isHome=true;}
  }
  function loop(now){
    frame=0;
    const elapsed=previous?(now-previous):0;
    const dt=clamp(elapsed*.001,0,.12);
    previous=now;
    if(playing&&!scrub){
      setTime(time+dt*rate);
      if(time>=duration){playing=false;showButton();}
    }
    if(reset)animateReset(now);
    const moved=controls.update(Math.max(.001,dt));
    if(!reset&&!isHome&&fullView&&(moved||requestDraw))frameOrbit();
    if(!reset&&!isHome&&!fullView){
      const x=controls.target.x,y=controls.target.y,z=controls.target.z;
      controls.target.clamp(limitA,limitB);
      if(x!==controls.target.x||y!==controls.target.y||z!==controls.target.z){
        camera.position.x+=controls.target.x-x;camera.position.y+=controls.target.y-y;
        camera.position.z+=controls.target.z-z;controls.update();
      }
    }
    const interacting=dragging||reset||moved||scrub||playing||now<settle;
    if(interacting&&elapsed>0&&elapsed<180&&!document.hidden){
      activeFor++;
      avg=.9*avg+.1*elapsed;
      if(activeFor>25&&avg>(compact?29:25)&&level>0){
        if(++streak>=10){level--;avg=17;streak=0;activeFor=0;}
      }else if(activeFor>95&&avg<18.9&&level<2){
        level++;activeFor=0;streak=0;
      }else streak=0;
    } else if(!interacting){avg=17;activeFor=0;}
    const quality=interacting?level:(compact&&(navigator.deviceMemory||4)<=2?2:3);
    if(machine.tune(quality<2 && controls.getDistance()>6.25)){
      animatePose=true;
    }
    if(quality!==paint.level){paint.setSize(w,h,quality);requestDraw=true;}
    if(animatePose)machine.update(time);
    if(requestDraw||animatePose||moved){
      stage.classList.toggle('explore',!fullView&&!isHome&&(controls.getDistance()<home.distance*.95||controls.target.distanceTo(home.target)>.65));
      // A tight near plane at a distance keeps the thin nameplates and fasteners
      // distinct. Near-field inspections automatically use a shorter clip range.
      const near=clamp((controls.getDistance()-5.35)*.041,.025,.57);
      if(Math.abs(camera.near-near)>.0002){camera.near=near;camera.updateProjectionMatrix();}
      paint.draw(!!moved||!!reset||requestDraw,animatePose);
      animatePose=requestDraw=false;
    }
    if((interacting||moved||requestDraw||animatePose)&&!frame&&!document.hidden)frame=requestAnimationFrame(loop);
  }
  const activePointers=new Set();
  canvas.addEventListener('pointerdown',e=>{
    activePointers.add(e.pointerId);
    if(e.button!==0||e.ctrlKey||e.shiftKey||e.metaKey||activePointers.size>1)fullView=false;
  },true);
  const forget=e=>activePointers.delete(e.pointerId);
  for(const ev of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(ev,forget,true);
  canvas.addEventListener('wheel',()=>{fullView=false;},{capture:true,passive:true});
  controls.addEventListener('start',()=>{cancelReset();isHome=false;dragging=true;regularMotion()});
  controls.addEventListener('change',()=>{requestDraw=true;if(!frame&&!document.hidden)frame=requestAnimationFrame(loop)});
  controls.addEventListener('end',()=>{dragging=false;regularMotion()});
  play.addEventListener('click',toggle);
  $('reset').addEventListener('click',()=>restore());
  speed.addEventListener('change',()=>{rate=Number(speed.value);trigger()});
  function seekTime(){
    setTime(Number(seek.value));
    if(time===duration)playing=false;
    showButton();regularMotion();
  }
  seek.addEventListener('input',seekTime);
  seek.addEventListener('pointerdown',()=>{scrub=true;wasRunning=playing;regularMotion()});
  function release(){
    if(scrub){scrub=false;playing=wasRunning&&time<duration;previous=performance.now();showButton();regularMotion();}
  }
  window.addEventListener('pointerup',release);window.addEventListener('pointercancel',release);
  window.addEventListener('keydown',e=>{
    if(e.target.closest('input,select,button')||e.altKey||e.ctrlKey||e.metaKey||e.repeat)return;
    if(e.code==='Space'){e.preventDefault();toggle();}
    if(e.code==='KeyR')restore();
  });
  document.addEventListener('visibilitychange',()=>{
    previous=performance.now();
    if(document.hidden){if(frame)cancelAnimationFrame(frame);frame=0;}
    else regularMotion();
  });
  new ResizeObserver(()=>{if(stage.clientWidth!==w||stage.clientHeight!==h)resize()}).observe(stage);
  canvas.addEventListener('webglcontextlost',e=>{
    e.preventDefault();if(frame)cancelAnimationFrame(frame);
    document.body.classList.remove('ready');$('message').textContent='正在恢复图形显示';
  });
  canvas.addEventListener('webglcontextrestored',()=>location.reload());
  setTime(0);showButton();resize();
  renderer.compile(scene,camera);
  paint.draw(true,true);
  window.SORTER_DATA=null;
  requestAnimationFrame(()=>document.body.classList.add('ready'));
  // No background render loop while the model and the camera are stationary.
  regularMotion();
}
launch().catch(error=>{
  console.error(error);
  $('loading').hidden=false;document.querySelector('.orbit').hidden=true;
  $('message').textContent=error.message||'模型载入失败，请检查本地资源。';
  dock.hidden=true;
});

})();
