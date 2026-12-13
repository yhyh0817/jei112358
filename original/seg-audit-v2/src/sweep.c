/* External check, all one-slot insertions after the same two deletions. Signed 64-bit only. */
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef int64_t Z;
#define MAX(a,b) ((a)>(b)?(a):(b))
#define MIN(a,b) ((a)<(b)?(a):(b))
#define INF ((Z)1<<60)
/* For row t the first 3 words are price, A-H, and sum of r before the window.
   They are followed by five index, value pairs. The changed columns have precomputed
   position, old value, and new value. Unchanged members of the prefix stay in top k. */
static inline Z top(int k,int a,int b,const Z*row,const Z*z,const Z*y,Z*kth,Z*next){
    int first=MAX(0,k-2),need=k-first;Z sum=row[2],pool[7];int n=0;
    if(z[0]<first){sum-=z[1];need++;}if(y[0]<first){sum-=y[1];need++;}
    for(int j=3;j<13;j+=2){Z ix=row[j];if(ix>=0&&ix!=a&&ix!=b)pool[n++]=row[j+1];}
    for(int l=0;l<2;l++){
        Z v=(l?y:z)[2];int t=n++;while(t&&pool[t-1]<v){pool[t]=pool[t-1];t--;}pool[t]=v;
    }
    if(n<=need||need<1){*next=*kth=0;return -INF;}
    for(int j=0;j<need;j++)sum+=pool[j];*kth=pool[need-1];*next=pool[need];return sum;
}
API int sweep(int n,int m,int k,int lower,const Z*rows,const Z*cells,int npairs,const int*pairs,
              int num,const int*id,const Z*lo,const Z*hi,const Z*sign,Z*out){
    if(n<=2||n>10000||m<1||m>3*n+2||k<1||k>=n||num<1||num>n)return -1;
    Z*mem=malloc((size_t)m*3*sizeof(Z));if(!mem)return -2;Z*cost=mem,*z=mem+m,*c=mem+2*m;
    for(int j=0;j<npairs;j++,out+=num){
        int a=pairs[2*j],b=pairs[2*j+1];if(a<0||b<0||a>=n||b>=n||a==b){free(mem);return -3;}
        const Z*x=cells+3*m*a,*y=cells+3*m*b,*row=rows;
        Z dmax=0,threshold=0,ds[2]={-INF,-INF},ts[2]={-INF,-INF};int all=0;
        for(int w=0;w<m;w++,row+=13,x+=3,y+=3){
            Z kth,next,t=top(k,a,b,row,x,y,&kth,&next);if(t<0){free(mem);return -4;}
            if(lower){
                Z d=t-row[1]+1;if(d<=0)continue;Z h=next+d;dmax=MAX(dmax,d);threshold=MAX(threshold,h);
                ds[0]=MAX(ds[0],d-row[0]);ds[1]=MAX(ds[1],d+row[0]);ts[0]=MAX(ts[0],h-row[0]);ts[1]=MAX(ts[1],h+row[0]);
            }else{
                if(t>=row[1]){all=1;break;}cost[w]=row[1]-t+kth;
            }
        }
        if(lower){
            for(int l=0;l<num;l++){
                int i=id[l],s=sign[i]>0;Z a=lo[i],b=hi[i];out[l]=(b-a<threshold||b<ts[s])?INF:MAX(a+dmax,ds[s]);
            }
        }else if(all){for(int l=0;l<num;l++)out[l]=hi[id[l]];}
        else for(int s=-1;s<=1;s+=2){
            int count=0;
            for(int q=0;q<m;q++){
                int w=s>0?q:m-q-1;Z v=cost[w];if(count&&v>=c[count-1])continue;
                Z at=s*rows[13*w]+v;while(count&&z[count-1]>=at)count--;z[count]=at;c[count]=v;count++;
            }
            int r=0;for(int l=0;l<num;l++){
                int i=id[l];if(sign[i]!=s)continue;while(r<count&&z[r]<=hi[i])r++;
                out[l]=(!r||hi[i]-c[r-1]<lo[i])?-INF:hi[i]-c[r-1];
            }
        }
    }
    free(mem);return 0;
}
