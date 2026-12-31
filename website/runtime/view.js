import * as T from './three.module.min.js'

const cameraPresets={
  overview:[.135,.195,.807,.66,135,-34],
  front:[.15,.23,.77,.72,130,-40],
  side:[.13,.195,.79,.68,0,-18],
  top:[.135,.2,.77,.68,90,-88],
  closeup:[.095,.1,.775,.42,140,-42]
}

function rotate(object,xyz,mat,i) {
  const r=9*i
  object.matrix.set(mat[r],mat[r+1],mat[r+2],xyz[3*i],
    mat[r+3],mat[r+4],mat[r+5],xyz[3*i+1],
    mat[r+6],mat[r+7],mat[r+8],xyz[3*i+2],0,0,0,1)
  object.matrixWorldNeedsUpdate=true
}
function shape(g,i) {
  const [x,y,z]=g.geom_size.slice(i*3,i*3+3)
  switch (g.geom_type[i]) {
    case 0:return new T.PlaneGeometry(6,6)
    case 2:return new T.SphereGeometry(x,16,12)
    case 3:return new T.CapsuleGeometry(x,2*y,4,12).rotateX(Math.PI/2)
    case 5:return new T.CylinderGeometry(x,x,2*y,24).rotateX(Math.PI/2)
    case 6:return new T.BoxGeometry(2*x,2*y,2*z)
    case 7:{
      const m=g.geom_dataid[i], start=g.mesh_vertadr[m], face=g.mesh_faceadr[m]
      const mesh=new T.BufferGeometry()
      mesh.setAttribute('position',new T.Float32BufferAttribute(g.mesh_vert.slice(3*start,3*(start+g.mesh_vertnum[m])),3))
      mesh.setIndex(new T.BufferAttribute(new Uint32Array(g.mesh_face.slice(3*face,3*(face+g.mesh_facenum[m]))),1))
      const flat=mesh.toNonIndexed()
      flat.computeVertexNormals()
      return flat
    }
    default:throw Error("Unknown scene geometry "+g.geom_type[i])
  }
}
export class StudioView {
  constructor(g, sensor=false) {
    this.scene=new T.Scene()
    this.scene.background=new T.Color(0x172534)
    this.orbit=[...cameraPresets.overview]
    this.cam=new T.PerspectiveCamera(44,4/3,.006,6)
    this.eyes=[0,1].map(i=>{
      const c=new T.PerspectiveCamera(g.cam_fovy[i],1,.004,6)
      c.matrixAutoUpdate=false
      return c
    })
    this.renderer=new T.WebGLRenderer({...(sensor?{canvas:new OffscreenCanvas(256,256)}:{}),antialias:true,preserveDrawingBuffer:true})
    this.renderer.setSize(sensor?256:800,sensor?256:600,false)
    this.renderer.shadowMap.enabled=true
    this.renderer.shadowMap.type=T.PCFSoftShadowMap
    this.renderer.shadowMap.autoUpdate=false
    this.renderer.shadowMap.needsUpdate=true
    const sun=new T.DirectionalLight(0xfff3dd,2.15)
    sun.position.set(.45,-.42,1.9)
    sun.target.position.set(.125,.2,.75)
    sun.castShadow=true
    Object.assign(sun.shadow.camera,{left:-.52,right:.52,bottom:-.52,top:.52,near:.08,far:2.5})
    sun.shadow.mapSize.set(1024,1024)
    sun.shadow.bias=-.00015
    sun.shadow.normalBias=.00065
    const sky=new T.HemisphereLight(0xf5f9ff,0xffefdf,1.55)
    sky.position.set(0,0,1)
    const rim=new T.DirectionalLight(0xcbe6ff,.75)
    rim.position.set(.4,1.1,1)
    this.scene.add(sun,sun.target,sky,rim)
    if(sensor){
      // Match the two 45° spotlights and camera headlight used by the course model.
      this.renderer.outputColorSpace=T.LinearSRGBColorSpace
      this.renderer.shadowMap.type=T.BasicShadowMap
      this.scene.remove(sun,sun.target,sky,rim)
      this.scene.background=new T.Color(.35,.4,.48)
      this.head=new T.DirectionalLight(0xffffff,.4*Math.PI)
      this.scene.add(new T.AmbientLight(0xffffff,.1*Math.PI),this.head,this.head.target)
      for(const [x,y,z,dx,dy,k] of [[.4,-.8,2.4,-.2,.3,.9],[-.6,.8,1.8,.2,-.3,.45]]){
        const lamp=new T.SpotLight(0xffffff,(g.light?.[x>0?0:1]??k)*Math.PI,0,Math.PI/4,1,0)
        lamp.position.set(x,y,z)
        lamp.target.position.set(x+dx,y+dy,z-1)
        lamp.castShadow=true
        lamp.shadow.mapSize.set(1536,1536)
        lamp.shadow.bias=-.00018
        lamp.shadow.normalBias=.0005
        lamp.shadow.camera.near=.4
        lamp.shadow.camera.far=4
        this.scene.add(lamp,lamp.target)
      }
    }
    const shapes=new Map(),materials=new Map()
    this.parts=[]
    this.sensor=sensor
    this.cookies=new Set(g.color_geoms||[])
    for(let i=0;i<g.geom_type.length;i++){
      if(g.geom_group[i]===3||g.geom_rgba[i*4+3]<.01&&!this.cookies.has(i))continue
      const mat=g.geom_matid[i], geo=g.geom_dataid[i]
      const rgb=mat>=0?g.mat_rgba.slice(4*mat,4*mat+3):g.geom_rgba.slice(4*i,4*i+3)
      const key=geo>=0?'mesh'+geo:'g'+i
      if(!shapes.has(key))shapes.set(key,shape(g,i))
      const color=new T.Color(...rgb).convertSRGBToLinear()
      const materialKey=color.getHexString()+'-'+(g.geom_bodyid[i]<=38)+(this.cookies.has(i)?'-'+i:'')
      if(sensor&&!materials.has(materialKey)){
        const mat=new T.MeshPhongMaterial({color:new T.Color(...rgb),specular:new T.Color(.035,.035,.035),shininess:64,side:T.DoubleSide,shadowSide:T.BackSide})
        mat.onBeforeCompile=shader=>{
          const lights=T.ShaderChunk.lights_pars_begin.replace(
            /return smoothstep\( coneCosine, penumbraCosine, angleCosine \);/,
            "return angleCosine<coneCosine ? 0.0 : pow(max(angleCosine,0.0),10.0);")
          shader.fragmentShader=shader.fragmentShader.replace("#include <lights_pars_begin>",lights)
        }
        materials.set(materialKey,mat)
      }
      if(!materials.has(materialKey))materials.set(materialKey,new T.MeshStandardMaterial({
        color,roughness:g.geom_bodyid[i]>41?.68:.53,metalness:g.geom_bodyid[i]<38?.17:.04,side:T.DoubleSide
      }))
      const part=new T.Mesh(shapes.get(key),materials.get(materialKey))
      part.matrixAutoUpdate=false;part.receiveShadow=true;part.castShadow=i>1
      part.visible=g.geom_rgba[i*4+3]>=.01
      this.scene.add(part)
      this.parts.push([i,part])
    }
    this.sun=sun
    if(sensor){
      this.rgba=new Uint8Array(256*256*4)
      this.rgb=this.eyes.map(()=>new Uint8Array(256*256*3))
      return
    }
    // Batch identical cookies in the display only. Maintain original draw order,
    // meshes and materials on both sensor cameras, including depth ties.
    const batches=new Map()
    for(const [i,obj] of this.parts){
      if(!this.cookies.has(i)||g.geom_type[i]!==6)continue
      const key=g.geom_size.slice(3*i,3*i+3).join(',')
      if(!batches.has(key))batches.set(key,[])
      batches.get(key).push(obj)
    }
    this.instances=[]
    for(const items of batches.values()){
      const first=items[0],mat=first.material.clone()
      mat.color.setRGB(1,1,1)
      const batch=new T.InstancedMesh(first.geometry,mat,items.length)
      batch.frustumCulled=false
      batch.castShadow=batch.receiveShadow=true
      batch.instanceMatrix.setUsage(T.DynamicDrawUsage)
      for(const obj of items)this.scene.remove(obj)
      this.scene.add(batch)
      this.instances.push([batch,items])
    }
    this.recolor=true
    // Only the display renderer can switch quality. The sensor renderer returned above.
    const gl=this.renderer.getContext(), info=gl.getExtension('WEBGL_debug_renderer_info')
    this.software=!!info&&/swiftshader|llvmpipe|software rasterizer|basic render/i.test(gl.getParameter(info.UNMASKED_RENDERER_WEBGL))
    this.compact=false
    this.mobile=matchMedia("(max-width: 740px), (pointer: coarse)").matches
    if(this.mobile)this.sun.shadow.mapSize.set(512,512)
    // Display lighting only. Never feed the inspection view to the controller.
    sky.intensity=1.12;sun.intensity=2.35
    sun.position.set(.02,-.25,2.2)
    const fill=new T.PointLight(0xffecd7,.42,1.5,2)
    fill.position.set(.11,.18,1.35)
    this.scene.add(fill)
    this.blend=new T.Quaternion()
    this.origin=new T.Vector3()
    this.prevMatrix=new T.Matrix4()
    this.originals=['hdViewport','frontPip','leftPip'].map(id=>document.getElementById(id))
    this.pips=this.originals.slice(1).map(image=>{
      const canvas=document.createElement('canvas')
      canvas.width=canvas.height=260
      canvas.style.cssText='position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none'
      image.after(canvas)
      image.style.opacity='0'
      image.liveCanvas=canvas
      return canvas
    })
    // Avoid JPEG encode/decode on each frame of a magnified live view.
    this.detailImage=document.getElementById('cameraDetailImage')
    this.detailCanvas=document.createElement('canvas')
    this.detailCanvas.width=this.detailCanvas.height=260
    this.detailCanvas.style.cssText='display:none;width:100%;border-radius:8px;cursor:zoom-out'
    this.detailCanvas.onclick=()=>this.detailImage.closest('dialog').close()
    this.detailImage.after(this.detailCanvas)
    this.hideDetail=()=>{
      this.detailImage.style.display=''
      this.detailCanvas.style.display='none'
    }
    this.detailImage.closest('dialog').addEventListener('close',this.hideDetail)
    const canvas=this.renderer.domElement
    canvas.style.cssText='position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none'
    canvas.id='wasmView'
    this.originals[0].after(canvas)
    this.originals[0].style.opacity='0'
  }
  updateCookies(rgba){
    this.recolor=true
    for(const [i,obj] of this.parts)if(this.cookies.has(i)){
      obj.visible=rgba[4*i+3]>.01
      obj.material.color.setRGB(rgba[4*i],rgba[4*i+1],rgba[4*i+2])
      if(!this.sensor)obj.material.color.convertSRGBToLinear()
    }
  }
  capture(data,frontOnly=false) {
    for(const [i,obj] of this.parts) rotate(obj,data.geom_xpos,data.geom_xmat,i)
    this.renderer.shadowMap.needsUpdate=true
    const gl=this.renderer.getContext()
    return this.eyes.map((cam,i)=>{
      if(frontOnly&&i>0)return undefined
      rotate(cam,data.cam_xpos,data.cam_xmat,i)
      this.head.position.setFromMatrixColumn(cam.matrix,2)
      this.head.target.position.set(0,0,0)
      this.renderer.render(this.scene,cam)
      const rgba=this.rgba, rgb=this.rgb[i]
      gl.readPixels(0,0,256,256,gl.RGBA,gl.UNSIGNED_BYTE,rgba)
      let k=0
      for(let y=255;y>=0;y--)for(let x=0;x<256;x++){
        const j=(y*256+x)*4
        rgb[k++]=rgba[j];rgb[k++]=rgba[j+1];rgb[k++]=rgba[j+2]
      }
      return rgb
    })
  }
  adjust(cmd) {
    if(cmd.preset)this.orbit=[...cameraPresets[cmd.preset]||cameraPresets.overview]
    else {
      let [x,y,z,d,a,e]=this.orbit
      a+=cmd.d_az||0
      e=Math.min(-5,Math.max(-89,e+(cmd.d_el||0)))
      d=Math.max(.25,Math.min(2.2,d*(1+(cmd.d_dist||0))))
      const theta=a*Math.PI/180,dx=(cmd.pan_dx||0)*d*.0018,dy=(cmd.pan_dy||0)*d*.0018
      this.orbit=[x+dx*Math.sin(theta)+dy*Math.cos(theta),y-dx*Math.cos(theta)+dy*Math.sin(theta),z,d,a,e]
    }
    this.render()
  }
  render(){
    const [x,y,z,d,a,e]=this.orbit, az=a*Math.PI/180,el=e*Math.PI/180
    this.cam.up.set(0,0,1)
    this.cam.position.set(x-d*Math.cos(el)*Math.cos(az),y-d*Math.cos(el)*Math.sin(az),z-d*Math.sin(el))
    this.cam.lookAt(x,y,z)
    this.renderer.setViewport(0,0,this.renderer.domElement.width,this.renderer.domElement.height)
    this.renderer.render(this.scene,this.cam)
  }
  interpolate(obj,xyz,r,i,alpha){
    const j=9*i,k=3*i
    const M=this.prevMatrix.set(r[j],r[j+1],r[j+2],xyz[k],r[j+3],r[j+4],r[j+5],xyz[k+1],r[j+6],r[j+7],r[j+8],xyz[k+2],0,0,0,1)
    this.origin.setFromMatrixPosition(M).lerp(obj.position.setFromMatrixPosition(obj.matrix),alpha)
    this.blend.setFromRotationMatrix(M).slerp(obj.quaternion.setFromRotationMatrix(obj.matrix),alpha)
    obj.matrix.makeRotationFromQuaternion(this.blend).setPosition(this.origin)
  }
  update(state,running=false,prev=null,alpha=1){
    const compact=this.mobile||(this.software&&running&&!state.finished)
    if(this.compact!==compact){
      this.compact=compact
      this.renderer.setSize(compact?640:800,compact?480:600,false)
    }
    const first=this.shown!==state
    this.shown=state
    for(const [i,obj] of this.parts){
      if(!obj.visible)continue
      rotate(obj,state.position,state.rotation,i)
      if(prev&&alpha<1&&(
        Math.abs(state.position[3*i]-prev.position[3*i])+Math.abs(state.position[3*i+1]-prev.position[3*i+1])+
        Math.abs(state.position[3*i+2]-prev.position[3*i+2])>1e-5||
        Math.abs(state.rotation[9*i]-prev.rotation[9*i])+Math.abs(state.rotation[9*i+1]-prev.rotation[9*i+1])+
        Math.abs(state.rotation[9*i+5]-prev.rotation[9*i+5])>1e-4)){
        this.interpolate(obj,prev.position,prev.rotation,i,alpha)
      }
    }
    for(const [batch,items] of this.instances){
      let n=0
      for(const obj of items)if(obj.visible){
        if(this.recolor)batch.setColorAt(n,obj.material.color)
        batch.setMatrixAt(n++,obj.matrix)
      }
      batch.count=n
      batch.instanceMatrix.needsUpdate=true
      if(this.recolor&&batch.instanceColor)batch.instanceColor.needsUpdate=true
    }
    this.recolor=false
    const shadows=!running||!this.fast
    if(shadows!==this.renderer.shadowMap.enabled)this.renderer.shadowMap.enabled=shadows
    this.renderer.shadowMap.needsUpdate=shadows&&first
    // Draw both previews side by side before copying either. Each view uses
    // the same presentation time as the main scene, including during replay.
    const r=this.renderer, size=260
    r.setScissorTest(true)
    for(const [i,c] of this.eyes.entries()){
      rotate(c,state.eyes,state.orient,i)
      if(prev&&alpha<1)this.interpolate(c,prev.eyes,prev.orient,i,alpha)
      r.setScissor(i*size,0,size,size)
      r.setViewport(i*size,0,size,size)
      r.render(this.scene,c)
    }
    r.setScissorTest(false)
    const detail=document.getElementById('cameraDetail')
    for(const [i,pip] of this.pips.entries()){
      pip.getContext('2d').drawImage(r.domElement,i*size,r.domElement.height-size,size,size,0,0,size,size)
      if(detail.open&&this.originals[i+1].alt===this.detailImage.alt){
        this.detailImage.style.display='none'
        this.detailCanvas.style.display='block'
        this.detailCanvas.getContext('2d').drawImage(pip,0,0)
      }
    }
    this.render()
  }
  close(){
    this.detailImage.closest('dialog').removeEventListener('close',this.hideDetail)
    this.hideDetail()
    this.detailCanvas.remove()
    for(const image of this.originals||[]){
      image.style.opacity=''
      image.liveCanvas?.remove()
      delete image.liveCanvas
    }
    this.renderer.domElement.remove?.()
    for(const [batch] of this.instances||[]){batch.dispose();batch.material.dispose()}
    for(const [,p] of this.parts){p.geometry.dispose();p.material.dispose()}
    this.scene.traverse(obj=>obj.shadow?.dispose())
    this.renderer.dispose()
    this.renderer.forceContextLoss()
  }
}
