// macOS demo only. Batch rows with the same nonzero columns before forming the
// contact Gram matrix. The engine's contact detection, solver, five no-slip
// iterations, sensors, integrator and substep count stay in use.
// This adapter uses the MuJoCo 3.17.0 ABI, including two exported engine helpers.
#include <mujoco/mujoco.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include <stdlib.h>
#if mjVERSION_HEADER != 3017000
#error "Revalidate MuJoCo ABI before enabling the demo accelerator"
#endif
extern void *mj_arenaAllocByte(mjData *,size_t,size_t);
extern void mj_effBuild(const mjModel *,mjData *,int,int);

enum {MAX_COLS=32, MAX_BLOCKS=384, MAX_N=4096, MAX_V=1024};
typedef struct {
  int row, rows, cols, offset;
  int indices[MAX_COLS], src[MAX_COLS];
} Block;

// The column set for a row is the support of J closed over inertia predecessors.
static int plan(const mjModel *m, mjData *d, Block *blocks, int *ny) {
  const int nr=d->nefc;
  int n=0;
  *ny=0;
  for(int i=0;i<nr;) {
    if(n>=MAX_BLOCKS) return 0;
    int jj=d->efc_J_rownnz[i], idx=d->efc_J_rowadr[i];
    const int *js=d->efc_J_colind+idx;
    if(jj>MAX_COLS || jj<=0) return 0;
    int end=i+1;
    while(end<nr && d->efc_J_rownnz[end]==jj &&
          !memcmp(js, d->efc_J_colind+d->efc_J_rowadr[end], (size_t)jj*sizeof(int))) ++end;
    Block *b=blocks+n++;
    b->row=i;b->rows=end-i;b->cols=0;b->offset=*ny;
    for(int j=0;j<jj;++j) {
      int v=js[j];
      int na=m->M_rownnz[v];
      const int *ii=m->M_colind+m->M_rowadr[v];
      for(int k=0;k<na;k++){
        int c=ii[k];
        if(b->cols && c<=b->indices[b->cols-1]) {
          int q=b->cols-1;
          while(q>=0 && c<b->indices[q]) --q;
          if(q<0 || b->indices[q]!=c) return 0;
          continue;
        }
        if(b->cols==MAX_COLS) return 0;
        b->indices[b->cols]=c;b->src[b->cols++]=-1;
      }
      if(!b->cols || b->indices[b->cols-1]!=v) return 0;
      b->src[b->cols-1]=j;
    }
    // Verify the triangular solve never needs a column outside this block.
    for(int k=0;k<b->cols;++k) {
      int v=b->indices[k], q=0;
      for(int t=0;t<m->M_rownnz[v]-1;t++){
        int c=m->M_colind[m->M_rowadr[v]+t];
        while(q<k && b->indices[q]<c)++q;
        if(q==k || b->indices[q]!=c)return 0;
      }
    }
    *ny+=b->cols*b->rows;
    i=end;
  }
  return n;
}

// Within a block solve the independent rows in parallel, column by column.
// The update order within each row matches sparse triangular substitution.
static void fill_y(const mjModel *m,mjData *d,const Block *b, const double *inv,double *restrict trans) {
  int h=b->rows,w=b->cols,i0=b->row;
  for(int i=0;i<h;i++){
    int adr=b->offset+i*w;
    d->efc_Y_rowadr[i0+i]=adr;
    d->efc_Y_rownnz[i0+i]=w;
    memcpy(d->efc_Y_colind+adr,b->indices,w*sizeof(int));
  }
  for(int k=0;k<w;k++){
    double *out=trans+k*h;
    int c=b->src[k];
    if(c<0)memset(out,0,h*sizeof(double));
    else for(int i=0;i<h;i++)out[i]=d->efc_J[d->efc_J_rowadr[i0+i]+c];
  }
  for(int k=w-1;k>=0;k--){
    int v=b->indices[k],adr=m->M_rowadr[v],q=0;
    double *a=trans+k*h;
    for(int j=0;j<m->M_rownnz[v]-1;++j) {
      int c=m->M_colind[adr+j];
      while(q<k && b->indices[q]<c)++q;
      double *dest=trans+q*h;
      const double f=-d->qLD[adr+j];
      if(f!=0) for(int i=0;i<h;++i)dest[i]+=a[i]*f;
    }
    const double scale=inv[v];
    for(int i=0;i<h;i++)a[i]*=scale;
    for(int i=0;i<h;i++)d->efc_Y[b->offset+i*w+k]=a[i];
  }
}

// Map a pair of blocks to a dense rectangular tile, summing only their shared
// DOFs. Transposed Y makes adjacent columns contiguous without changing the
// accumulation order. The tiled loop exposes independent dot products to SIMD.
static inline void tile(double *restrict res, int stride, const Block *a,
                         const Block *b, const double *y, const double *yt){
  int l[MAX_COLS],r[MAX_COLS],n=0;
  for(int i=0,j=0;i<a->cols && j<b->cols;){
    int x=a->indices[i],z=b->indices[j];
    if(x==z){l[n]=i;r[n++]=j*b->rows;}
    i+=x<=z;j+=z<=x;
  }
  const int w=b->rows;
  for(int i=0;i<a->rows;++i){
    const double *left=y+a->offset+i*a->cols;
    const double *right=yt+b->offset;
    double *dst=res+i*stride;
    int j=0;
    for(;j+8<=w;j+=8){
      double sum[8]={0};
      if(n==6) {
        #pragma clang loop unroll(full)
        for(int k=0;k<6;k++) {
          const double fac=left[l[k]];
          const double *t=right+r[k]+j;
          for(int q=0;q<8;q++)sum[q]+=fac*t[q];
        }
      } else for(int k=0;k<n;k++) {
        const double fac=left[l[k]];
        const double *t=right+r[k]+j;
        for(int q=0;q<8;q++)sum[q]+=fac*t[q];
      }
      memcpy(dst+j,sum,sizeof sum);
    }
    for(;j<w;j++){
      double val=0;
      for(int k=0;k<n;k++)val+=left[l[k]]*right[r[k]+j];
      dst[j]=val;
    }
  }
}

typedef void (*Worker)(const mjModel*, mjData*, void*, int, int);
extern void mju_dispatch(const mjModel*, mjData*, Worker, void*, int);

enum {WORDS=(MAX_BLOCKS+63)/64};
typedef struct {
  Block *blocks;
  int *widths, *offsets;
  int words;
  const uint64_t (*pattern)[WORDS];
  const double *yt;
  int order[MAX_BLOCKS];
} Work;

// Blocks write disjoint rows and only read each other's previously computed Y.
static void fill_blocks(const mjModel *m,mjData *d,void *arg,int thread,int task) {
    const Work *w=arg;
    const int i=w->order[task];
    Block* blocks=w->blocks;
    const int *offsets=w->offsets,*widths=w->widths;
    const int words=w->words;
    const uint64_t (*pattern)[WORDS]=w->pattern;
    const double *yt=w->yt;
    Block *a=blocks+i;
    int base=offsets[i],stride=widths[i],off=0,diag=0;
    int *cols=d->efc_AR_colind+base;
    for(int p=0;p<words;p++){
      uint64_t mask=pattern[i][p];
      while(mask){
        int t=64*p+__builtin_ctzll(mask); mask&=mask-1;
        Block *b=blocks+t;
        if(i==t)diag=off;
        for(int j=0;j<b->rows;j++)cols[off+j]=b->row+j;
        tile(d->efc_AR+base+off,stride,a,b,d->efc_Y,yt);
        off+=b->rows;
      }
    }
    for(int j=0;j<a->rows;j++){
      int adr=base+j*stride,row=a->row+j;
      if(j)memcpy(d->efc_AR_colind+adr,cols,stride*sizeof(int));
      d->efc_AR_rowadr[row]=adr;
      d->efc_AR_rownnz[row]=stride;
      d->efc_AR[adr+diag+j]+=d->efc_R[row];
    }
  }

static int project(const mjModel *m,mjData *d) {
  int n=d->nefc;
  if(!n)return 1;
  if(m->nv>MAX_V || n>MAX_N)return 0;
  Block blocks[MAX_BLOCKS];
  int ny=0,nb=plan(m,d,blocks,&ny);
  if(nb==0)return 0;
  int widths[MAX_BLOCKS], offsets[MAX_BLOCKS];
  // Keep one bit for each block sharing a column. No zero-valued entry is
  // dropped if its column occurs in the sparse pattern.
  int words=(nb+63)/64;
  uint64_t bycol[MAX_V][WORDS], pattern[MAX_BLOCKS][WORDS];
  memset(bycol,0,m->nv*sizeof bycol[0]);
  for(int i=0;i<nb;i++)for(int c=0;c<blocks[i].cols;c++)
    bycol[blocks[i].indices[c]][i/64]|=UINT64_C(1)<<(i%64);
  int na=0;
  for(int i=0;i<nb;i++){
    int w=0;
    for(int p=0;p<words;p++){
      uint64_t mask=0;
      for(int c=0;c<blocks[i].cols;c++)mask|=bycol[blocks[i].indices[c]][p];
      pattern[i][p]=mask;
      while(mask){
        int t=64*p+__builtin_ctzll(mask);
        w+=blocks[t].rows;mask&=mask-1;
      }
    }
    widths[i]=w;offsets[i]=na;na+=w*blocks[i].rows;
  }
  if(d->parena+d->pstack+12ULL*(na+ny)+16ULL*n+ny*sizeof(double)+8192>d->narena)return 0;
  const size_t arena_start=d->parena;
  d->nA=na;d->nY=ny;
  #define RESERVE(x,k,T) d->efc_##x=mj_arenaAllocByte(d,sizeof(T)*(k),_Alignof(T))
  RESERVE(Y_rownnz,n,int);RESERVE(Y_rowadr,n,int);
  RESERVE(Y,ny,double);RESERVE(Y_colind,ny,int);
  RESERVE(AR_rownnz,n,int);RESERVE(AR_rowadr,n,int);
  RESERVE(AR,na,double);RESERVE(AR_colind,na,int);
  #undef RESERVE
  if(!d->efc_Y_rownnz || !d->efc_Y_rowadr || !d->efc_Y || !d->efc_Y_colind ||
     !d->efc_AR_rownnz || !d->efc_AR_rowadr || !d->efc_AR || !d->efc_AR_colind) {
    d->parena=arena_start;
    d->nA=0;d->nY=0;
    return 0;
  }
  mj_markStack(d);
  double *yt=mj_stackAllocNum(d,ny);
  double inv[MAX_V];
  for(int i=0;i<m->nv;i++)inv[i]=1.0/sqrt(d->qLD[m->M_rowadr[i]+m->M_rownnz[i]-1]);
  for(int i=0;i<nb;i++)fill_y(m,d,blocks+i,inv,yt+blocks[i].offset);
  Work work={blocks,widths,offsets,words,pattern,yt,{0}};
  int lo=0,hi=nb;
  for (int i=0; i<nb; ++i) {
    if (widths[i]>24)work.order[lo++]=i;
    else work.order[--hi]=i;
  }
  mju_dispatch(m,d,fill_blocks,&work,nb);
  mj_freeStack(d);
  return 1;
}

#include "noslip.inc"
static void island_task(const mjModel *m, mjData *d, void* order, int thread, int task){
  mj_solNoSlip_island(m,d,((const int*)order)[task],m->opt.noslip_iterations);
}

// Keep the original Newton and NoSlip stages, running the latter in parallel
// across disconnected groups only. Every group's local order stays unchanged.
static void parallel_tail(const mjModel *m, mjData *d) {
  if (d->nisland<2 || d->nisland>MAX_BLOCKS || d->nefc>MAX_N ||
      mjcb_control || d->efm_active) {
    mj_forwardSkip(m,d,mjSTAGE_POS,0);
    return;
  }
  mj_fwdVelocity(m,d);
  mj_sensorVel(m,d);
  mj_fwdActuation(m,d);
  mj_fwdAcceleration(m,d);
  // The public constraint entry otherwise runs both stages inline.
  mjModel newton=*m;
  newton.opt.noslip_iterations=0;
  mj_fwdConstraint(&newton,d);
  int order[MAX_BLOCKS];
  int lo=0,hi=d->nisland;
  for (int i=0; i<d->nisland; ++i) {
    if (d->island_nefc[i]>24)order[lo++]=i;
    else order[--hi]=i;
  }
  mju_dispatch(m,d,island_task,order,d->nisland);
  dualFinish(m,d);
  d->flg_rnepost=0;
  mj_sensorAcc(m,d);
}

int a3_ok(const mjModel *m) {
  return mj_version()==mjVERSION_HEADER && m->opt.enableflags==0 &&
    m->opt.disableflags==0 && m->opt.integrator==mjINT_IMPLICITFAST &&
    m->opt.solver==mjSOL_NEWTON && m->opt.noslip_iterations>0 &&
    mj_isSparse(m) && mj_isDual(m) && !m->nflex && !m->nplugin;
}
int a3_step(const mjModel *m,mjData *d) {
  if(!a3_ok(m)){mj_step(m,d);return -1;}
  mj_checkPos(m,d);mj_checkVel(m,d);
  d->flg_energypos=0;
  mj_fwdKinematics(m,d);mj_makeM(m,d);mj_factorM(m,d);
  mj_collision(m,d);mj_makeConstraint(m,d);mj_island(m,d);
  int ok=project(m,d);
  if(!ok)mj_projectConstraint(m,d);
  mj_transmission(m,d);mj_effBuild(m,d,0,1);mj_sensorPos(m,d);
  if(!d->flg_energypos)d->energy[0]=d->energy[1]=0;
  parallel_tail(m,d);
  mj_checkAcc(m,d);
  mj_implicit(m,d);
  return ok;
}

#include "vision.inc"
