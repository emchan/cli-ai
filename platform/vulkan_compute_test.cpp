// Minimal Vulkan compute correctness test (RADV / gfx1103).
// Usage: vulkan_compute_test <shader.spv>
// Computes c[i] = a[i]*2 + b[i] for N=1e6 floats on the GPU and
// verifies against CPU. Prints PASS/FAIL lines; exit 0 on PASS.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static void die(const char* what, VkResult r) {
    fprintf(stderr, "FAIL %s: VkResult=%d\n", what, (int)r);
    exit(1);
}
#define VKCHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) die(#x, _r); } while (0)

static uint32_t find_mem_type(VkPhysicalDevice pd, uint32_t type_bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "FAIL no memory type\n"); exit(1);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s shader.spv\n", argv[0]); return 2; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "FAIL cannot open spv\n"); return 2; }
    fseek(f, 0, SEEK_END); long spv_size = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(spv_size / 4);
    if (fread(spv.data(), 1, spv_size, f) != (size_t)spv_size) { fprintf(stderr, "FAIL read spv\n"); return 2; }
    fclose(f);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    VKCHK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t ndev = 0;
    VKCHK(vkEnumeratePhysicalDevices(inst, &ndev, nullptr));
    std::vector<VkPhysicalDevice> devs(ndev);
    VKCHK(vkEnumeratePhysicalDevices(inst, &ndev, devs.data()));
    VkPhysicalDevice pd = nullptr;
    VkPhysicalDeviceProperties props{};
    for (auto d : devs) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
        printf("device: %s type=%u api=%u.%u.%u\n", p.deviceName, (unsigned)p.deviceType,
               VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
        if (!pd && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { pd = d; props = p; }
        if (!pd) { pd = d; props = p; }
    }
    if (!pd) { fprintf(stderr, "FAIL no physical device\n"); return 1; }
    // prefer integrated GPU if we initially took the first device
    for (auto d : devs) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { pd = d; props = p; break; }
    }
    printf("using: %s\n", props.deviceName);

    uint32_t qfam = UINT32_MAX;
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
    for (uint32_t i = 0; i < nqf; i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    if (qfam == UINT32_MAX) { fprintf(stderr, "FAIL no compute queue\n"); return 1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    VKCHK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    const uint32_t N = 1000000;
    const VkDeviceSize bytes = (VkDeviceSize)N * sizeof(float);
    std::vector<float> ha(N), hb(N), hc(N, 0.0f);
    for (uint32_t i = 0; i < N; i++) { ha[i] = i * 0.001f; hb[i] = 1.0f; }

    struct Buf { VkBuffer buf; VkDeviceMemory mem; void* data; };
    auto make_buf = [&](bool upload, const float* src) -> Buf {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        Buf b; VKCHK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem_type(pd, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VKCHK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        VKCHK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        VKCHK(vkMapMemory(dev, b.mem, 0, bytes, 0, &b.data));
        if (upload) memcpy(b.data, src, bytes);
        return b;
    };
    Buf A = make_buf(true, ha.data());
    Buf B = make_buf(true, hb.data());
    Buf C = make_buf(false, nullptr);

    VkDescriptorSetLayoutBinding binds[3] = {};
    for (uint32_t i = 0; i < 3; i++) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutBinding* bp = binds;
    VkDescriptorSetLayoutCreateInfo dsci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsci.bindingCount = 3; dsci.pBindings = bp;
    VkDescriptorSetLayout dsl;
    VKCHK(vkCreateDescriptorSetLayout(dev, &dsci, nullptr, &dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    VKCHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = spv_size; sci.pCode = spv.data();
    VkShaderModule shader;
    VKCHK(vkCreateShaderModule(dev, &sci, nullptr, &shader));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.layout = pl; cpci.basePipelineIndex = -1;
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = shader; stage.pName = "main";
    cpci.stage = stage;
    VkPipeline pipe;
    VKCHK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool pool;
    VKCHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool));
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VKCHK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    Buf* bufs[3] = {&A, &B, &C};
    for (uint32_t i = 0; i < 3; i++) {
        VkDescriptorBufferInfo bi{bufs[i]->buf, 0, bytes};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds; w.dstBinding = i; w.dstArrayElement = 0;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.descriptorCount = 1; w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = qfam;
    VkCommandPool cpool;
    VKCHK(vkCreateCommandPool(dev, &cpi, nullptr, &cpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VKCHK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    auto record_and_submit = [&](bool reuse) {
        if (reuse) VKCHK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(N), &N);
        vkCmdDispatch(cmd, (N + 255) / 256, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VKCHK(vkEndCommandBuffer(cmd));
        VkFence fence;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHK(vkCreateFence(dev, &fi, nullptr, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VKCHK(vkQueueSubmit(queue, 1, &si, fence));
        VkResult wr = vkWaitForFences(dev, 1, &fence, VK_TRUE, 120ull * 1000000000ull);
        if (wr != VK_SUCCESS) die("fence wait (timeout=GPU hang?)", wr);
        vkDestroyFence(dev, fence, nullptr);
    };

    record_and_submit(false);
    memcpy(hc.data(), C.data, bytes);
    double maxerr = 0;
    for (uint32_t i = 0; i < N; i++) {
        double ref = (double)ha[i] * 2.0 + (double)hb[i];
        double d = fabs((double)hc[i] - ref);
        if (d > maxerr) maxerr = d;
    }
    printf("Vulkan compute 1M elems: maxerr=%g %s\n", maxerr, maxerr < 1e-3 ? "PASS" : "FAIL");

    int fails = 0;
    for (int it = 0; it < 20; it++) {
        record_and_submit(true);
        float v0 = ((float*)C.data)[12345];
        double ref = (double)ha[12345] * 2.0 + (double)hb[12345];
        if (fabs((double)v0 - ref) > 1e-3) { fails++; printf("churn iter%d mismatch v=%f ref=%f\n", it, v0, ref); break; }
    }
    printf("Vulkan compute churn 20 dispatches: fails=%d %s\n", fails, fails == 0 ? "PASS" : "FAIL");
    printf("VULKAN_COMPUTE_DONE\n");
    return (maxerr < 1e-3 && fails == 0) ? 0 : 2;
}
