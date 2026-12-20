#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define CHECK(x) do{auto e=(x); if(e!=hipSuccess){printf("HIP ERROR %d at %s:%d\n",(int)e,__FILE__,__LINE__); return 1;}}while(0)
__global__ void fill_pattern(unsigned char* p, size_t n){ size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; size_t stride=gridDim.x*(size_t)blockDim.x; for(size_t k=i;k<n;k+=stride) p[k]=(unsigned char)(k%251); }
__global__ void sum_bytes(const unsigned char* p, size_t n, unsigned long long* out){ size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; size_t stride=gridDim.x*(size_t)blockDim.x; unsigned long long s=0; for(size_t k=i;k<n;k+=stride) s+=p[k]; atomicAdd(out,s); }

int main(){
  // Test A: hipHostMallocMapped basic write-from-GPU/read-on-host coherence
  {
    size_t n=64*1024*1024;
    unsigned char* hp=nullptr; float* dev=nullptr;
    auto e=hipHostMalloc(&hp,n,hipHostMallocMapped);
    printf("A hipHostMallocMapped 64MB: err=%d ptr=%p\n",(int)e,(void*)hp); if(e) return 1;
    e=hipHostGetDevicePointer((void**)&dev,(void*)hp,0); printf("A hipHostGetDevicePointer: err=%d dev=%p\n",(int)e,(void*)dev); if(e) return 1;
    fill_pattern<<<256,256>>>((unsigned char*)dev,n);
    e=hipDeviceSynchronize(); printf("A kernel sync: err=%d\n",(int)e); if(e) return 1;
    size_t bad=0; for(size_t i=0;i<n;i++) if(hp[i]!=(unsigned char)(i%251)) bad++;
    printf("A coherence host-read-after-GPU-write: bad=%zu/%zu %s\n",bad,n,bad==0?"PASS":"FAIL");
    // host writes, GPU reads
    for(size_t i=0;i<n;i++) hp[i]=(unsigned char)(i%241);
    unsigned long long *dout=nullptr; CHECK(hipMalloc(&dout,8)); CHECK(hipMemset(dout,0,8));
    sum_bytes<<<256,256>>>((unsigned char*)dev,n,dout);
    CHECK(hipDeviceSynchronize());
    unsigned long long hsum=0; CHECK(hipMemcpy(&hsum,dout,8,hipMemcpyDeviceToHost));
    unsigned long long ref=0; for(size_t i=0;i<n;i++) ref+=(unsigned char)(i%241);
    printf("A GPU-read-host-written sum: got=%llu ref=%llu %s\n",hsum,ref,hsum==ref?"PASS":"FAIL");
    hipHostFree(hp); hipFree(dout);
  }
  // Test B: file mmap + hipHostRegisterMapped (llama.cpp-style weight mapping)
  {
    const char* path="/tmp/mmap_gtt_test.bin";
    size_t n=256*1024*1024;
    int fd=open(path,O_CREAT|O_RDWR,0644); if(fd<0){perror("open");return 1;}
    if(ftruncate(fd,n)!=0){perror("ftruncate");return 1;}
    unsigned char* mp=(unsigned char*)mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    if(mp==MAP_FAILED){perror("mmap");return 1;}
    for(size_t i=0;i<n;i++) mp[i]=(unsigned char)(i%253);
    auto e=hipHostRegister(mp,n,hipHostRegisterMapped);
    printf("B hipHostRegisterMapped file-mmap 256MB: err=%d\n",(int)e);
    if(e==hipSuccess){
      float* dev=nullptr; e=hipHostGetDevicePointer((void**)&dev,(void*)mp,0);
      printf("B getDevicePointer: err=%d dev=%p\n",(int)e,(void*)dev);
      unsigned long long *dout=nullptr; CHECK(hipMalloc(&dout,8)); CHECK(hipMemset(dout,0,8));
      sum_bytes<<<512,256>>>((unsigned char*)dev,n,dout);
      e=hipDeviceSynchronize(); printf("B kernel sync: err=%d\n",(int)e);
      unsigned long long hsum=0; if(e==hipSuccess) CHECK(hipMemcpy(&hsum,dout,8,hipMemcpyDeviceToHost));
      unsigned long long ref=0; for(size_t i=0;i<n;i++) ref+=(unsigned char)(i%253);
      printf("B GPU-read-mmapfile sum: got=%llu ref=%llu %s\n",hsum,ref,(e==hipSuccess&&hsum==ref)?"PASS":"FAIL");
      hipFree(dout);
      e=hipHostUnregister(mp); printf("B hipHostUnregister: err=%d\n",(int)e);
    }
    munmap(mp,n); close(fd); unlink(path);
  }
  // Test C: churn mapped allocations
  {
    int fails=0;
    for(int it=0;it<30;it++){
      size_t n=32*1024*1024;
      unsigned char* hp=nullptr;
      auto e=hipHostMalloc(&hp,n,hipHostMallocMapped);
      if(e){printf("C iter%d alloc FAIL err=%d\n",it,(int)e); fails++; break;}
      float* dev=nullptr; hipHostGetDevicePointer((void**)&dev,(void*)hp,0);
      fill_pattern<<<128,256>>>((unsigned char*)dev,n);
      e=hipDeviceSynchronize();
      if(e){printf("C iter%d kernel FAIL err=%d\n",it,(int)e); fails++; hipHostFree(hp); break;}
      hipHostFree(hp);
    }
    printf("C churn 30x hipHostMallocMapped 32MB + kernel: fails=%d %s\n",fails,fails==0?"PASS":"FAIL");
  }
  // Test D: large mapped allocations (aggregate 4 GiB), touch from GPU
  {
    const int chunks=16; size_t each=256*1024*1024;
    std::vector<unsigned char*> ptrs;
    int fails=0;
    for(int c=0;c<chunks;c++){
      unsigned char* hp=nullptr;
      auto e=hipHostMalloc(&hp,each,hipHostMallocMapped);
      if(e){printf("D chunk%d alloc FAIL err=%d\n",c,(int)e); fails++; break;}
      float* dev=nullptr; hipHostGetDevicePointer((void**)&dev,(void*)hp,0);
      fill_pattern<<<256,256>>>((unsigned char*)dev,each);
      e=hipDeviceSynchronize();
      if(e){printf("D chunk%d kernel FAIL err=%d\n",c,(int)e); fails++; ptrs.push_back(hp); break;}
      ptrs.push_back(hp);
    }
    size_t bad=0;
    if(!fails) for(auto hp:ptrs) for(size_t i=0;i<each;i+=4096) if(hp[i]!=(unsigned char)(i%251)) bad++;
    printf("D large mapped aggregate %d chunks x256MB: fails=%d badsamples=%zu %s\n",chunks,fails,bad,(fails==0&&bad==0)?"PASS":"FAIL");
    for(auto hp:ptrs) hipHostFree(hp);
  }
  printf("MMAP_GTT_TEST_DONE\n");
  return 0;
}
