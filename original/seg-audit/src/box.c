/* Four-reader price-box audit, D10. No optimization-library dependencies.
 * All scores are sums. Distinguish inability to prune from a feasible point.
 * The interface exposes the DP for independent small-instance tests.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define MAXN 1024
#define BIG 1.0e60
#define EPS 1.0e-8
#define LOW(a,b) ((a)<(b)?(a):(b))
#define HIGH(a,b) ((a)>(b)?(a):(b))
static const int pop[8]={0,1,1,2,1,2,2,3};
typedef struct { double a[4]; } Costs;
typedef struct { double a[8]; int j[8]; } Slopes;
typedef struct { double obj; int use; } Line;
static inline Line tangent(int n,const Costs* f,double lam,int *ki){
    Line out={0,0};
    for(int i=0;i<n;i++){
        double v=f[i].a[0];int k=0;
        for(int j=1;j<4;j++){
            double t=f[i].a[j]+j*lam;
            if(t<v){v=t;k=j;}
        }
        if(ki)ki[i]=k;
        out.use+=k;out.obj+=f[i].a[k];
    }
    return out;
}
/* Return exact DP when early==0, or a lower bound > target when an early cut is available. */
static inline double strip(int n,const Costs* f,int B,double *lambda,double target,int early){
    if(B<0)return BIG;
    if(B>=3*n){double s=0;for(int i=0;i<n;i++)s+=f[i].a[3];return s;}
    int ki[MAXN];double lam=*lambda;Line z=tangent(n,f,lam,ki);
    if(early && z.obj+lam*(z.use-B)>target+EPS)return z.obj+lam*(z.use-B);
    if(z.use==B)return z.obj;
    /* All options are allowed. Lines from all-zero or all-three are global affine upper
       supports to the lower envelope, including at negative multipliers. */
    Line a={0,3*n},b={0,0};
    if(z.use>B){a=z;for(int i=0;i<n;i++)b.obj+=f[i].a[0];}
    else {b=z;for(int i=0;i<n;i++)a.obj+=f[i].a[3];}
    for(int it=0;it<15;it++){
        double next=(b.obj-a.obj)/(a.use-b.use);
        lam=next;z=tangent(n,f,lam,ki);
        if(early && z.obj+lam*(z.use-B)>target+EPS){*lambda=lam;return z.obj+lam*(z.use-B);}
        if(z.use==B){*lambda=lam;return z.obj;}
        if(z.use==a.use||z.use==b.use||abs(z.use-B)<=1)break;
        if(z.use>B)a=z;else b=z;
    }
    *lambda=lam;
    int D=B-z.use,L=LOW(0,D)-12,U=HIGH(0,D)+12,W=U-L+1;
    double p[3*MAXN+32],q[3*MAXN+32];double *x=p,*y=q;
    for(int j=0;j<W;j++)x[j]=BIG;x[-L]=0;
    for(int i=0;i<n;i++){
        for(int j=0;j<W;j++)y[j]=BIG;
        for(int k=0;k<4;k++){
            int shift=k-ki[i],start=HIGH(0,-shift),end=LOW(W,W-shift);double v=f[i].a[k];
            for(int j=start;j<end;j++){
                double a0=x[j]+v;if(a0<y[j+shift])y[j+shift]=a0;
            }
        }
        double *tmp=x;x=y;y=tmp;
    }
    return x[D-L];
}
API double dp_test(int n,const Costs *f,int b,double lam){
    if(n<=0||n>MAXN||b<0||b>3*n)return -BIG;
    return strip(n,f,b,&lam,0.,0);
}
static inline void supports(int n,const double *vals,const double *c,Slopes *S){
    for(int i=0;i<n;i++)for(int s=0;s<8;s++){
        const double *v=vals+32*i+4*s;int j=0;double best=v[0]-c[0];
        for(int k=1;k<4;k++)if(v[k]-c[k]>best){j=k;best=v[k]-c[k];}
        S[i].a[s]=v[j];S[i].j[s]=j;
    }
}
static inline void collapse(int n,const Slopes *S,const int *nom,const double *p,Costs *f){
    for(int i=0;i<n;i++){
        double val[4]={BIG,BIG,BIG,BIG};
        for(int s=0;s<8;s++){
            double tmp=S[i].a[s]-p[S[i].j[s]];int b=pop[s];
            if(tmp<val[b])val[b]=tmp;
        }
        for(int b=0;b<4;b++)f[i].a[b]=val[b]+p[nom[i]];
    }
}
typedef struct {
    int n,B,limit,count,cuts,checks,improvements,unresolved,depth,cap,recording,graphcuts,maxdepth;
    const double *knots;const int *ptr;
    double T,lambda,price[4],smallest,closest;
    const int*nom;const double *vals; Slopes S[MAXN];Costs C[MAXN];
    unsigned char*record;
} Env;
static inline void feasible(Env*e,const double *p){
    supports(e->n,e->vals,p,e->S);collapse(e->n,e->S,e->nom,p,e->C);
    while(e->B>=0){e->checks++;double v=strip(e->n,e->C,e->B,&e->lambda,e->T,1);
        if(v>e->T-1e-10)break;
        for(int j=0;j<4;j++)e->price[j]=p[j];e->improvements++;e->B--;
    }
}
static int connected(Env*e,const double*lo,const double*hi){
    int adj[4]={1,2,4,8},ix=0;
    for(int j=0;j<4;j++)for(int k=j+1;k<4;k++){
        double L=lo[j]-hi[k]-1e-11,H=hi[j]-lo[k]+1e-11;
        int a=e->ptr[ix],b=e->ptr[ix+1],end=b;ix++;
        while(a<b){int m=(a+b)>>1;if(e->knots[m]<L)a=m+1;else b=m;}
        if(a<end && e->knots[a]<=H){adj[j]|=1<<k;adj[k]|=1<<j;}
    }
    int set=1;
    for(int pass=0;pass<3;pass++)for(int j=0;j<4;j++)if((set>>j)&1)set|=adj[j];
    return set==15;
}
static void visit(Env*e,const double *lo,const double *hi,int depth){
    if(e->unresolved||e->B<0)return;
    if(depth>e->maxdepth){e->cap++;return;}
    if(e->count>=e->limit||depth>120){e->unresolved=1;return;}
    int id=e->count++;e->depth=HIGH(e->depth,depth);
    if(!connected(e,lo,hi)){
        if(e->recording)e->record[id]=4;
        e->cuts++;e->graphcuts++;return;
    }
    double c[4],p[4];int split=1;
    for(int j=0;j<4;j++){
        c[j]=(lo[j]+hi[j])*.5;if(hi[j]-lo[j]>hi[split]-lo[split])split=j;
    }
    supports(e->n,e->vals,c,e->S);p[0]=0;
    int k=0;double closest=BIG;
    for(;k<8;k++){
        for(int j=1;j<4;j++)p[j]=(k&(1<<(j-1)))?hi[j]:lo[j];
        collapse(e->n,e->S,e->nom,p,e->C);
        double bound=strip(e->n,e->C,e->B,&e->lambda,e->T,1);
        if(bound<=e->T+EPS)break;
        if(bound<closest)closest=bound;
    }
    if(k==8){
        if(e->recording)e->record[id]=0;
        e->cuts++;if(closest-e->T<e->closest)e->closest=closest-e->T;return;
    }
    if(!e->recording){
        feasible(e,c);feasible(e,p);if(e->B<0)return;
    }
    if(c[split]==lo[split]||c[split]==hi[split]||hi[split]-lo[split]<1.e-13){e->unresolved=1;return;}
    double l[4],h[4];for(int j=0;j<4;j++){l[j]=lo[j];h[j]=hi[j];}l[split]=h[split]=c[split];
    if(e->recording)e->record[id]=(unsigned char)split;
    visit(e,lo,h,depth+1);visit(e,l,hi,depth+1);
}
API int box_solve(int n,const double *vals,const int*nom,const double*lo,const double*hi,double target,int budget,int limit,double *price,double *stats,unsigned char *record,int proof,const double *knots,const int *ptr){
    if(n<=0||n>MAXN||budget<0||budget>3*n||limit<=0)return -1;
    Env *e=calloc(1,sizeof(Env));if(!e)return -1;
    e->n=n;e->B=budget;e->limit=limit;e->T=target;e->nom=nom;e->vals=vals;e->closest=BIG;e->recording=proof;e->record=record;
    e->lambda=.005;e->knots=knots;e->ptr=ptr;
    if(!proof)feasible(e,price);
    if(!proof){
        int depths[4]={5,9,13,18};
        for(int it=0;it<4;it++){
            e->maxdepth=depths[it];e->cap=0;visit(e,lo,hi,0);
            if(!e->cap||e->unresolved||e->B<0)break;
        }
    }
    if(proof||e->cap){e->maxdepth=120;visit(e,lo,hi,0);}
    if(e->improvements)for(int j=0;j<4;j++)price[j]=e->price[j];
    stats[0]=e->count;stats[1]=e->cuts;stats[2]=e->checks;stats[3]=e->depth;stats[4]=e->closest;stats[5]=e->improvements;stats[6]=e->unresolved;stats[7]=e->graphcuts;
    int result=e->B+1;free(e);return result;
}
