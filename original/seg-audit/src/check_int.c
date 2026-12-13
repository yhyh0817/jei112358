/* Independent proof checker for one collection of leaf boxes.
 * Every decision bound in this translation unit uses signed 64-bit integers.
 * A successful certificate must dominate the rounded-up threshold at all corners.
 * Lagrange cuts are optional shortcuts; ambiguous corners use full budget DP.
 */
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef int64_t i64;
#define INF ((i64)1<<60)
#define MIN(a,b) ((a)<(b)?(a):(b))
static const int count[8]={0,1,1,2,1,2,2,3};
static i64 corner(int n,int b,const i64 *f,i64 target,i64 *lambda,i64 *dpcount){
    i64 l=*lambda;int a=0,c=3*n; i64 x=0,y=0;
    for(int i=0;i<n;i++){x+=f[4*i];y+=f[4*i+3];}
    for(int it=0;it<22;it++){
        i64 val=0;int used=0;
        for(int i=0;i<n;i++){
            const i64* z=f+4*i;int j=0;
            for(int k=1;k<=3;k++)if(z[k]+k*l<z[j]+j*l)j=k;
            val+=z[j];used+=j;
        }
        i64 bound=val+(used-b)*l;
        if(bound>target||used==b){*lambda=l;return bound;}
        if(used<b){a=used;x=val;}else{c=used;y=val;}
        i64 next=(x-y)/(c-a);if(l==next)break;l=next;
    }
    (*dpcount)++;*lambda=l;
    int sign=b<=3*n-b?1:-1,B=b<=3*n-b?b:3*n-b;
    i64 A[3073],C[3073],*old=A,*next=C;old[0]=0;
    for(int i=0;i<n;i++){
        const i64 *r=f+4*i+(sign==1?0:3);int limit=MIN(B,3*i+3),prev=MIN(B,3*i);
        for(int k=0;k<=limit;k++)next[k]=INF;
        for(int d=0;d<=3;d++)for(int k=d;k<=limit&&k<=prev+d;k++){
            i64 val=old[k-d]+r[sign*d];if(val<next[k])next[k]=val;
        }
        i64 *t=old;old=next;next=t;
    }
    return old[B];
}
API int check_leaves(int n,const i64 *V,const int*nom,int b,i64 target,int m,const i64 *lo,const i64 *hi,i64 *out){
    if(n<1||n>1024||b<0||b>=3*n||m<0)return -2;
    i64 minslack=INF,dpcount=0,lambda=0;int idx[8192];i64 f[4096];
    for(int h=0;h<m;h++){
        const i64 *a=lo+4*h,*z=hi+4*h;i64 center[4];
        for(int j=0;j<4;j++)center[j]=(a[j]+z[j])/2;
        for(int t=0;t<8*n;t++){
            const i64*row=V+4*t;int j=0;
            for(int k=1;k<4;k++)if(row[k]-center[k]>row[j]-center[j])j=k;
            idx[t]=j;
        }
        for(int v=0;v<8;v++){
            i64 p[4]={0,0,0,0};for(int k=1;k<4;k++)p[k]=(v&(1<<(k-1)))?z[k]:a[k];
            for(int i=0;i<n;i++){
                for(int j=0;j<4;j++)f[4*i+j]=INF;
                for(int s=0;s<8;s++){
                    int j=idx[8*i+s];i64 val=V[32*i+4*s+j]-p[j]+p[nom[i]];
                    if(val<f[4*i+count[s]])f[4*i+count[s]]=val;
                }
            }
            i64 lower=corner(n,b,f,target,&lambda,&dpcount);
            if(lower<=target){out[0]=v;out[1]=lower;out[2]=target;return h+1;}
            if(lower-target<minslack)minslack=lower-target;
        }
    }
    out[0]=dpcount;out[1]=minslack;out[2]=8*m;return 0;
}
