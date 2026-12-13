/* Independent fixed-point decisions. No search intervals, V2 calls or precomputed answers. */
#include <stdint.h>
#include <stdlib.h>
#define API __declspec(dllexport)
typedef int64_t v64;
static inline v64 pos(v64 x){return x>0?x:0;}
static inline v64 gain(v64 u,v64 x,v64 w){return pos(u-w)-pos(x-w);}
/* Given one price, update the sorted prefix by removing two entries and inserting their defaults. */
static inline v64 boundary(int k,const v64 *p,const v64 *a,const v64 *b,int ia,int ib,int lower,v64 *pivot){
    int offset=k>2?k-2:0,need=k-offset,sz=0;v64 sum=p[2],v[7];
    if(a[0]<offset){sum-=a[1];need++;}
    if(b[0]<offset){sum-=b[1];need++;}
    for(int j=0;j<5;j++){v64 h=p[3+j];if(h>=0&&h!=ia&&h!=ib)v[sz++]=p[8+j];}
    v[sz++]=a[2];v[sz++]=b[2];
    for(int i=sz-2;i<sz;i++){v64 t=v[i];int j=i;while(j>0&&v[j-1]<t){v[j]=v[j-1];--j;}v[j]=t;}
    if(need<1||need>=sz)abort();
    for(int j=0;j<need;j++)sum+=v[j];*pivot=v[need-1+lower];return sum;
}
/* Lower side requires every price to fail, upper side needs one successful price.
   Increasing one savings value can add only its excess over the kth entry.
   Decreasing it can lose at most its excess over entry k+1. */
API int endpoints(int m,int k,int lower,const v64 *rows,const v64 *info,const v64 *bounds,int count,const int *pairs,int w,const int *hidden,uint8_t *out){
 if(!m||!k||!w)return -1;
 int *live=(int*)malloc(sizeof(int)*w);if(!live)return -2;
 for(int t=0;t<count;t++,out+=w){
    int a=pairs[t*2],b=pairs[t*2+1],len=0;const v64 *p=rows,*x=info+3*m*a,*y=info+3*m*b;
    for(int f=0;f<w;f++){if(lower){live[len++]=f;out[f]=3;}else if(out[f])live[len++]=f;}
    int automatic=0;
    for(int j=0;j<m&&len;j++,p+=13,x+=3,y+=3){
        v64 pivot=0,sm=boundary(k,p,x,y,a,b,lower,&pivot);
        if(sm>=p[1]){
            if(!lower){automatic=1;break;}
            int kept=0;
            for(int q=0;q<len;q++){
                int f=live[q];const v64 *z=bounds+3*hidden[f];v64 r=gain(z[1],z[0],z[2]*p[0]);
                if(sm-pos(r-pivot)<p[1]){out[f]=2;live[kept++]=f;}else out[f]=0;
            }len=kept;
        }else if(!lower){
            int kept=0;
            for(int q=0;q<len;q++){
                int f=live[q];const v64 *z=bounds+3*hidden[f];v64 r=gain(z[1],z[0],z[2]*p[0]);
                if(sm+pos(r-pivot)>=p[1]){out[f]|=8;}else live[kept++]=f;
            }len=kept;
        }
    }
    if(!lower&&!automatic)for(int f=0;f<w;f++)out[f]=(out[f]==11?1:out[f]==10?4:0);
    if(!lower&&automatic)for(int f=0;f<w;f++)out[f]&=3;
 }
 free(live);return 0;
}
API int passes(int m,int k,int lower,const v64 *rows,const v64 *info,const v64 *bounds,int a,int b,int i,v64 val){
 const v64 *p=rows,*x=info+3*m*a,*y=info+3*m*b,*z=bounds+3*i;
 for(int j=0;j<m;j++,p+=13,x+=3,y+=3){
    v64 pivot=0,sm=boundary(k,p,x,y,a,b,lower,&pivot),w=z[2]*p[0];
    if(lower&&sm<p[1])continue;
    if(!lower&&sm>=p[1])return 1;
    v64 r=gain(z[1],val,w);
    if(lower)sm-=pos(gain(z[1],z[0],w)-(r>pivot?r:pivot));else sm+=pos(r-pivot);
    if(sm>=p[1])return 1-lower;
 }return lower;
}
