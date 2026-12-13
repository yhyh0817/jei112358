/* V4 internal comparator B. Compile original top() once in this unit, unchanged.
   Save price information by deletion pair, scan remaining costs by candidate.
   No monotone stack, dominance list, merge, or six-number lower summary. */
#include "sweep.c"
API int cached(int n,int m,int k,int lower,const Z *rows,const Z*cells,int npairs,const int*pairs,
               int num,const int*id,const Z*lo,const Z*hi,const Z*sign,Z*out){
    if(n<=2||n>10000||m<1||m>3*n+2||k<1||k>=n||num<1||num>n)return -1;
    Z*mem=malloc((size_t)m*3*sizeof(Z));if(!mem)return -2;
    Z*price=mem,*cost=mem+m,*need=mem+2*m;
    for(int j=0;j<npairs;j++,out+=num){
        int a=pairs[2*j],b=pairs[2*j+1];if(a<0||b<0||a>=n||b>=n||a==b){free(mem);return -3;}
        const Z*x=cells+3*m*a,*y=cells+3*m*b,*row=rows;
        int size=0,all=0; Z cheapest=INF,p0=0;
        for(int w=0;w<m;w++,row+=13,x+=3,y+=3){
            Z kth,next,t=top(k,a,b,row,x,y,&kth,&next);if(t<0){free(mem);return -4;}
            if(lower){
                Z d=t-row[1]+1;if(d<=0)continue;
                cost[size]=d; need[size]=next+d; price[size++]=row[0];
            }else{
                if(t>=row[1]){all=1;break;}
                Z c=row[1]-t+kth; cost[size]=c; price[size++]=row[0];
                if(c<cheapest){cheapest=c;p0=row[0];}
            }
        }
        if(lower){
            for(int r=0;r<num;r++){
                int i=id[r];Z val=lo[i],s=sign[i];
                for(int w=0;w<size;w++){
                    Z from=MAX(lo[i],s*price[w]);
                    if(hi[i]-from<need[w]){val=INF;break;}
                    val=MAX(val,from+cost[w]);
                }
                out[r]=val;
            }
        }else if(all){for(int r=0;r<num;r++)out[r]=hi[id[r]];}
        else{
            for(int r=0;r<num;r++){
                int i=id[r];Z s=sign[i],u=hi[i],width=u-lo[i];
                if(width<cheapest){out[r]=-INF;continue;}
                if(s*p0+cheapest<=u){out[r]=u-cheapest;continue;}
                Z best=width+1;
                for(int w=0;w<size;w++){
                    Z c=cost[w];if(c<best && c+s*price[w]<=u){best=c;if(c==cheapest)break;}
                }
                out[r]=best<=width?u-best:-INF;
            }
        }
    }
    free(mem);return 0;
}
