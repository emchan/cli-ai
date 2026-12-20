#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdlib>
#define CHECK(x) do{auto e=(x); if(e!=hipSuccess){printf("HIP ERROR %d at %s:%d\n",(int)e,__FILE__,__LINE__); return 1;}}while(0)
__global__ void vadd(const float* a, const float* b, float* c, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) c[i]=a[i]+b[i];}
int main(){
  int dev=0; CHECK(hipGetDevice(&dev));
  hipDeviceProp_t prop; CHECK(hipGetDeviceProperties(&prop,dev));
  printf("HIP device: %s arch=%s SM=%d.%d warp=%d memMB=%zu clockRateKHz=%d\n", prop.name, prop.gcnArchName, prop.major, prop.minor, prop.warpSize, (size_t)prop.totalGlobalMem/1048576, prop.clockRate);
  const int N=1<<20;
  std::vector<float> a(N),b(N),c(N),ref(N);
  for(int i=0;i<N;i++){a[i]=i*0.001f; b[i]=1.0f/(1+i%97); ref[i]=a[i]+b[i];}
  float *da,*db,*dc; CHECK(hipMalloc(&da,N*sizeof(float))); CHECK(hipMalloc(&db,N*sizeof(float))); CHECK(hipMalloc(&dc,N*sizeof(float)));
  CHECK(hipMemcpy(da,a.data(),N*sizeof(float),hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db,b.data(),N*sizeof(float),hipMemcpyHostToDevice));
  vadd<<<(N+255)/256,256>>>(da,db,dc,N);
  CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(c.data(),dc,N*sizeof(float),hipMemcpyDeviceToHost));
  double maxerr=0; for(int i=0;i<N;i++) maxerr=fmax(maxerr,fabs((double)c[i]-ref[i]));
  printf("vectorAdd: maxerr=%g %s\n", maxerr, maxerr==0?"PASS":"FAIL");
  // rocBLAS GEMM vs CPU (fp32, 256^3)
  const int M=256,Nn=256,K=256;
  std::vector<float> A(M*K),B(K*Nn),C(M*Nn,0),Cref(M*Nn,0);
  srand(42); for(auto &x:A)x=(rand()%2000-1000)/500.0f; for(auto &x:B)x=(rand()%2000-1000)/500.0f;
  for(int j=0;j<Nn;j++)for(int k=0;k<K;k++){float bkj=B[k+j*K]; for(int i=0;i<M;i++)Cref[i+j*M]+=A[i+k*M]*bkj;}
  float *dA,*dB,*dC; CHECK(hipMalloc(&dA,M*K*4)); CHECK(hipMalloc(&dB,K*Nn*4)); CHECK(hipMalloc(&dC,M*Nn*4));
  CHECK(hipMemcpy(dA,A.data(),M*K*4,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dB,B.data(),K*Nn*4,hipMemcpyHostToDevice));
  rocblas_handle h; auto st=rocblas_create_handle(&h); printf("rocblas_create_handle=%d\n",(int)st);
  float alpha=1,beta=0;
  st=rocblas_sgemm(h,rocblas_operation_none,rocblas_operation_none,M,Nn,K,&alpha,dA,M,dB,K,&beta,dC,M);
  printf("rocblas_sgemm=%d\n",(int)st);
  CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(C.data(),dC,M*Nn*4,hipMemcpyDeviceToHost));
  double gerr=0; for(int i=0;i<M*Nn;i++)gerr=fmax(gerr,fabs((double)C[i]-Cref[i]));
  printf("rocBLAS GEMM 256^3: maxerr=%g %s\n", gerr, gerr<0.05?"PASS":"FAIL");
  // allocation churn
  int fails=0;
  for(int i=0;i<50;i++){void* p=nullptr; auto e=hipMalloc(&p,64*1024*1024); if(e!=hipSuccess){fails++; break;} hipFree(p);}
  printf("alloc churn 50x64MB: fails=%d %s\n", fails, fails==0?"PASS":"FAIL");
  printf("HIP_TEST_DONE\n");
  return (maxerr==0 && gerr<0.05 && fails==0)?0:2;
}
