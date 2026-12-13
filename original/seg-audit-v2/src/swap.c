/* Public audit, two removals j,h and one addition i. No hidden scores are inputs. */
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef int64_t Z;
#define INF ((Z)1<<60)
#define MAX(a,b) ((a)>(b)?(a):(b))
#define MIN(a,b) ((a)<(b)?(a):(b))
/* q stores price, sum of upper hinges, sum of untouched prefix, r, rank, sorting, replacement. */
static inline Z limit(int n,int m,int k,const Z*data,const Z*upper,const Z*s,Z H,int j,int h,int i,int reject){
    int start=MAX(0,k-3),end=MIN(n,k+3);Z threshold=-INF;
    for(int v=0;v<m;v++,data+=4*n+3){
        Z p=data[0],A=data[1],prefix=data[2],pool[9];const Z*r=data+3,*rank=r+n,*order=rank+n,*replacement=order+n;
        int need=k-start,q=2;
        if(rank[j]<start){prefix-=r[j];need++;}if(rank[h]<start){prefix-=r[h];need++;}if(rank[i]<start){prefix-=r[i];need++;}
        pool[0]=replacement[j];pool[1]=replacement[h];
        for(int a=start;a<end;a++){int t=(int)order[a];if(t!=i&&t!=j&&t!=h)pool[q++]=r[t];}
        for(int x=1;x<q;x++){Z a=pool[x];int y=x;while(y&&pool[y-1]<a){pool[y]=pool[y-1];y--;}pool[y]=a;}
        if(q<need||need<1)return -INF-1;
        for(int x=0;x<need-1;x++)prefix+=pool[x];
        if(A-prefix-pool[need-1]<=H)return INF;
        Z sp=s[i]*p,remain=A-prefix-MAX(upper[i]-sp,0);
        if(remain<=H)threshold=MAX(threshold,sp+H-remain);
        if(reject&&threshold>=upper[i])return INF;
    }
    return threshold;
}
API int repeated(int n,int m,int k,const Z*data,const Z*upper,const Z*s,Z H,int count,const int*triples,Z*out,int reject){
    if(n<3||n>10000||k<1||k>=n||m<1)return -1;
    for(int x=0;x<count;x++){
        int j=triples[3*x],h=triples[3*x+1],i=triples[3*x+2];
        if(j<0||j>=n||h<0||h>=n||i<0||i>=n||j==h||j==i||h==i)return -2;
        out[x]=limit(n,m,k,data,upper,s,H,j,h,i,reject);if(out[x]<-INF)return -3;
    }return 0;
}
