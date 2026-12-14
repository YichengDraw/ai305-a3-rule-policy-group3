export class BrowserPolicy {
  constructor(weights) {
    this.w = new Float64Array(weights)
    this.s = new Float64Array(24)
    this.v = new Float64Array(this.w.length/33)
  }
  act(q, ctrl) {
    const {w,s,v} = this
    for(let j=0;j<7;++j){s[j]=q[j];s[j+8]=ctrl[j]}
    s[7]=4*(q[7]+q[8])
    s[15]=ctrl[14]*8
    let peak=-Infinity,dist=Infinity
    for(let i=0,k=0;i<w.length;i+=33,++k){
      let d=0
      for(let j=0;j<24;++j)d+=(s[j]-w[i+j])**2
      dist=Math.min(dist,d)
      v[k]=-d*w[i+24]
      peak=Math.max(peak,v[k])
    }
    this.distance=Math.sqrt(dist)
    let sum=0
    const out=new Float64Array(8)
    for(let k=0;k<v.length;++k){
      const a=Math.exp(v[k]-peak)
      if(a<1e-14)continue
      sum+=a
      for(let j=0;j<8;++j) out[j]+=a*w[k*33+25+j]
    }
    for(let j=0;j<8;++j){
      s[16+j]=.91*s[16+j]+.09*s[j]
      out[j]/=sum
    }
    return out
  }
}
