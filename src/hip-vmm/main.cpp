#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>
#include <print>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define HIP_CHECK(expr)                                                     \
    do {                                                                    \
        hipError_t err = (expr);                                            \
        if (err != hipSuccess) {                                            \
            std::cerr << "HIP error: " << hipGetErrorString(err)            \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";     \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

constexpr std::size_t imageW = 1920;
constexpr std::size_t imageH = 1080;
constexpr std::size_t tileW = imageW / 5;
constexpr std::size_t tileH = imageH / 5;
constexpr std::size_t channels = 4;

static std::size_t alignUp(std::size_t value, std::size_t alignment) { return ((value + alignment - 1) / alignment) * alignment; }

static bool vmmSupported(int device)
{
    int supprted = 0;
    HIP_CHECK(hipDeviceGetAttribute(&supprted, hipDeviceAttributeVirtualMemoryManagementSupported, device));
    return supprted != 0;
}

static std::filesystem::path getDeviceModulePath() { return "main.hipfb"; }

class Device {
public:
    int deviceId = -1;
    int texturePitchAlignment = -1;
    bool virtualMemoryManagementSupported = 0;
    bool sparseHipArraySupported = 0;

    explicit Device(int id) : deviceId(id)
    {
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, deviceId));
        sparseHipArraySupported = prop.sparseHipArraySupported;

        int vmmSupported = 0;
        HIP_CHECK(hipDeviceGetAttribute(&vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, deviceId));
        virtualMemoryManagementSupported = vmmSupported != 0;

        HIP_CHECK(hipDeviceGetAttribute(&texturePitchAlignment, hipDeviceAttributeTexturePitchAlignment, deviceId));

        std::println("GPU name: {}", prop.name);
        std::println("GPU arch: {}", prop.gcnArchName);
        std::println("VMM support: {}", virtualMemoryManagementSupported);
        std::println("Sparse Array support: {}", sparseHipArraySupported);
        std::println("Texture Pitch Alignment: {}", texturePitchAlignment);
    }

    std::size_t getAlignedTexturePitchBytes(std::size_t widthBytes) const
    {
        if (texturePitchAlignment <= 0) {
            return widthBytes;
        }

        return alignUp(widthBytes, static_cast<std::size_t>(texturePitchAlignment));
    }

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

static void writePng(const std::filesystem::path& outputPath, const std::vector<uchar4>& hostPixels, std::size_t imageW, std::size_t imageH)
{
    const int writeOk = stbi_write_png(
        outputPath.string().c_str(),
        static_cast<int>(imageW),
        static_cast<int>(imageH),
        4,
        hostPixels.data(),
        static_cast<int>(imageW * sizeof(uchar4)));
    if (writeOk == 0) {
        std::cerr << "Failed to write PNG: " << outputPath << "\n";
        std::exit(1);
    }
}

static std::vector<std::uint8_t> makeTilePixels(
    std::size_t tileW,
    std::size_t tileH,
    std::size_t tileIndex)
{
    constexpr std::size_t channels = 4;
    std::mt19937 rng(static_cast<std::mt19937::result_type>(tileIndex));
    std::uniform_int_distribution<int> colorDist(0, 255);
    const std::uint8_t r = static_cast<std::uint8_t>(colorDist(rng));
    const std::uint8_t g = static_cast<std::uint8_t>(colorDist(rng));
    const std::uint8_t b = static_cast<std::uint8_t>(colorDist(rng));

    std::vector<std::uint8_t> tilePixels(tileW * tileH * channels);
    for (std::size_t i = 0; i < tileW * tileH; ++i) {
        tilePixels[i * channels + 0] = r;
        tilePixels[i * channels + 1] = g;
        tilePixels[i * channels + 2] = b;
        tilePixels[i * channels + 3] = 255;
    }

    return tilePixels;
}

static void renderTextureToPng(hipTextureObject_t texObj, std::size_t imageW, std::size_t imageH, const std::filesystem::path& outputPath)
{
    hipModule_t module = nullptr;
    hipFunction_t kernel = nullptr;
    uchar4* devicePixels = nullptr;

    HIP_CHECK(hipModuleLoad(&module, getDeviceModulePath().string().c_str()));
    HIP_CHECK(hipModuleGetFunction(&kernel, module, "test_texture"));

    const std::size_t pixelCount = imageW * imageH;
    std::vector<uchar4> hostPixels(pixelCount);
    HIP_CHECK(hipMalloc(&devicePixels, pixelCount * sizeof(uchar4)));

    int2 res = make_int2(static_cast<int>(imageW), static_cast<int>(imageH));
    void* kernelArgs[] = { &devicePixels, &texObj, &res };

    constexpr std::uint32_t blockSize = 1024;
    const std::uint32_t gridSize = static_cast<std::uint32_t>((pixelCount + blockSize - 1) / blockSize);

    HIP_CHECK(hipModuleLaunchKernel(
        kernel,
        gridSize, 1, 1,
        blockSize, 1, 1,
        0,
        nullptr,
        kernelArgs,
        nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(
        hostPixels.data(),
        devicePixels,
        hostPixels.size() * sizeof(uchar4),
        hipMemcpyDeviceToHost));

    writePng(outputPath, hostPixels, imageW, imageH);

    std::println("Test saved: {}", outputPath.string());

    HIP_CHECK(hipFree(devicePixels));
    HIP_CHECK(hipModuleUnload(module));
}

static void test_texture(const std::filesystem::path& output_png)
{
    hipChannelFormatDesc channelDesc = hipCreateChannelDesc<uchar4>();

    hipArray_t array = nullptr;
    hipTextureObject_t texObj = nullptr;

    HIP_CHECK(hipMallocArray(&array, &channelDesc, imageW, imageH, 0));

    hipResourceDesc resDesc{};
    std::memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = hipResourceTypeArray;
    resDesc.res.array.array = array;

    hipTextureDesc texDesc{};
    std::memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = hipAddressModeClamp;
    texDesc.addressMode[1] = hipAddressModeClamp;
    texDesc.filterMode = hipFilterModePoint;
    texDesc.readMode = hipReadModeElementType;
    texDesc.normalizedCoords = 0;

    HIP_CHECK(hipCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    const std::size_t srcPitch = tileW * channels;
    const std::size_t widthBytes = tileW * channels;
    const std::size_t tilesPerRow = imageW / tileW;

    for (std::size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (std::size_t tileX = 0; tileX < imageW; tileX += tileW) {
            const std::size_t tileIndex = (tileY / tileH) * tilesPerRow + (tileX / tileW);
            const std::vector<std::uint8_t> tilePixels = makeTilePixels(tileW, tileH, tileIndex);

            HIP_CHECK(hipMemcpy2DToArray(
                array,
                tileX * channels,
                tileY,
                tilePixels.data(),
                srcPitch,
                widthBytes,
                tileH,
                hipMemcpyHostToDevice));
        }
    }

    renderTextureToPng(texObj, imageW, imageH, output_png);

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipFreeArray(array));
}

static void test_texture_vmm(const Device& device, const std::filesystem::path& output_png)
{
    if (!device.virtualMemoryManagementSupported) {
        std::cerr << "test_texture_vmm skipped: virtual memory management is not supported on this device\n";
        return;
    }

    hipChannelFormatDesc channelDesc = hipCreateChannelDesc<uchar4>();

    hipMemAllocationProp allocProp{};
    allocProp.type = hipMemAllocationTypePinned;
    allocProp.requestedHandleType = hipMemHandleTypeNone;
    allocProp.location.type = hipMemLocationTypeDevice;
    allocProp.location.id = device.deviceId;

    std::size_t granularity = 0;
    HIP_CHECK(hipMemGetAllocationGranularity(
        &granularity,
        &allocProp,
        hipMemAllocationGranularityMinimum));

    const std::size_t pitchBytes = device.getAlignedTexturePitchBytes(imageW * sizeof(uchar4));
    const std::size_t imageBytes = pitchBytes * imageH;
    const std::size_t alignedBytes = alignUp(imageBytes, granularity);

    void* reservedPtr = nullptr;
    HIP_CHECK(hipMemAddressReserve(&reservedPtr, alignedBytes, granularity, nullptr, 0));

    hipMemGenericAllocationHandle_t allocationHandle = nullptr;
    HIP_CHECK(hipMemCreate(&allocationHandle, alignedBytes, &allocProp, 0));
    HIP_CHECK(hipMemMap(reservedPtr, alignedBytes, 0, allocationHandle, 0));

    hipMemAccessDesc accessDesc{};
    accessDesc.location.type = hipMemLocationTypeDevice;
    accessDesc.location.id = device.deviceId;
    accessDesc.flags = hipMemAccessFlagsProtReadWrite;
    HIP_CHECK(hipMemSetAccess(reservedPtr, alignedBytes, &accessDesc, 1));

    const std::size_t tilesPerRow = imageW / tileW;

    for (std::size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (std::size_t tileX = 0; tileX < imageW; tileX += tileW) {
            const std::size_t tileIndex = (tileY / tileH) * tilesPerRow + (tileX / tileW);
            const std::vector<std::uint8_t> tilePixels = makeTilePixels(tileW, tileH, tileIndex);

            HIP_CHECK(hipMemcpy2D(
                static_cast<char*>(reservedPtr) + tileY * pitchBytes + tileX * sizeof(uchar4),
                pitchBytes,
                tilePixels.data(),
                tileW * sizeof(uchar4),
                tileW * sizeof(uchar4),
                tileH,
                hipMemcpyHostToDevice));
        }
    }

    hipResourceDesc resDesc{};
    std::memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = hipResourceTypePitch2D;
    resDesc.res.pitch2D.devPtr = reservedPtr;
    resDesc.res.pitch2D.desc = channelDesc;
    resDesc.res.pitch2D.width = imageW;
    resDesc.res.pitch2D.height = imageH;
    resDesc.res.pitch2D.pitchInBytes = pitchBytes;

    hipTextureDesc texDesc{};
    std::memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = hipAddressModeClamp;
    texDesc.addressMode[1] = hipAddressModeClamp;
    texDesc.filterMode = hipFilterModePoint;
    texDesc.readMode = hipReadModeElementType;
    texDesc.normalizedCoords = 0;

    hipTextureObject_t texObj = nullptr;
    HIP_CHECK(hipCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    renderTextureToPng(texObj, imageW, imageH, output_png);

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipMemUnmap(reservedPtr, alignedBytes));
    HIP_CHECK(hipMemRelease(allocationHandle));
    HIP_CHECK(hipMemAddressFree(reservedPtr, alignedBytes));
}

static void test_texture_vmm_late_map(const Device& device, const std::filesystem::path& output_png)
{
    if (!device.virtualMemoryManagementSupported) {
        std::cerr << "test_texture_vmm_late_map skipped: virtual memory management is not supported on this device\n";
        return;
    }

    hipMemAllocationProp allocProp{};
    allocProp.type = hipMemAllocationTypePinned;
    allocProp.requestedHandleType = hipMemHandleTypeNone;
    allocProp.location.type = hipMemLocationTypeDevice;
    allocProp.location.id = device.deviceId;

    std::size_t granularity = 0;
    HIP_CHECK(hipMemGetAllocationGranularity(
        &granularity,
        &allocProp,
        hipMemAllocationGranularityMinimum));

    const std::size_t pitchBytes = device.getAlignedTexturePitchBytes(imageW * sizeof(uchar4));
    const std::size_t imageBytes = pitchBytes * imageH;
    const std::size_t alignedBytes = alignUp(imageBytes, granularity);

    void* reservedPtr = nullptr;
    HIP_CHECK(hipMemAddressReserve(&reservedPtr, alignedBytes, granularity, nullptr, 0));
    hipMemAccessDesc accessDesc{};
    accessDesc.location.type = hipMemLocationTypeDevice;
    accessDesc.location.id = device.deviceId;
    accessDesc.flags = hipMemAccessFlagsProtReadWrite;
    HIP_CHECK(hipMemSetAccess(reservedPtr, alignedBytes, &accessDesc, 1));

    hipChannelFormatDesc channelDesc = hipCreateChannelDesc<uchar4>();
    hipResourceDesc resDesc{};
    std::memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = hipResourceTypePitch2D;
    resDesc.res.pitch2D.devPtr = reservedPtr;
    resDesc.res.pitch2D.desc = channelDesc;
    resDesc.res.pitch2D.width = imageW;
    resDesc.res.pitch2D.height = imageH;
    resDesc.res.pitch2D.pitchInBytes = pitchBytes;

    hipTextureDesc texDesc{};
    std::memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = hipAddressModeClamp;
    texDesc.addressMode[1] = hipAddressModeClamp;
    texDesc.filterMode = hipFilterModePoint;
    texDesc.readMode = hipReadModeElementType;
    texDesc.normalizedCoords = 0;

    hipTextureObject_t texObj = nullptr;
    HIP_CHECK(hipCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    hipMemGenericAllocationHandle_t allocationHandle = nullptr;
    HIP_CHECK(hipMemCreate(&allocationHandle, alignedBytes, &allocProp, 0));
    HIP_CHECK(hipMemMap(reservedPtr, alignedBytes, 0, allocationHandle, 0));

    const std::size_t tilesPerRow = imageW / tileW;

    for (std::size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (std::size_t tileX = 0; tileX < imageW; tileX += tileW) {
            const std::size_t tileIndex = (tileY / tileH) * tilesPerRow + (tileX / tileW);
            const std::vector<std::uint8_t> tilePixels = makeTilePixels(tileW, tileH, tileIndex);

            HIP_CHECK(hipMemcpy2D(
                static_cast<char*>(reservedPtr) + tileY * pitchBytes + tileX * sizeof(uchar4),
                pitchBytes,
                tilePixels.data(),
                tileW * sizeof(uchar4),
                tileW * sizeof(uchar4),
                tileH,
                hipMemcpyHostToDevice));
        }
    }

    renderTextureToPng(texObj, imageW, imageH, output_png);

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipMemUnmap(reservedPtr, alignedBytes));
    HIP_CHECK(hipMemRelease(allocationHandle));
    HIP_CHECK(hipMemAddressFree(reservedPtr, alignedBytes));
}

static void test_texture_vmm_late_map2(const Device& device, const std::filesystem::path& output_png)
{
    if (!device.virtualMemoryManagementSupported) {
        std::cerr << "test_texture_vmm_late_map skipped: virtual memory management is not supported on this device\n";
        return;
    }

    hipMemAllocationProp allocProp{};
    allocProp.type = hipMemAllocationTypePinned;
    allocProp.requestedHandleType = hipMemHandleTypeNone;
    allocProp.location.type = hipMemLocationTypeDevice;
    allocProp.location.id = device.deviceId;

    std::size_t granularity = 0;
    HIP_CHECK(hipMemGetAllocationGranularity(
        &granularity,
        &allocProp,
        hipMemAllocationGranularityMinimum));

    const std::size_t pitchBytes = device.getAlignedTexturePitchBytes(imageW * sizeof(uchar4));
    const std::size_t imageBytes = pitchBytes * imageH;
    const std::size_t alignedBytes = alignUp(imageBytes, granularity);

    void* reservedPtr = nullptr;
    HIP_CHECK(hipMemAddressReserve(&reservedPtr, alignedBytes, granularity, nullptr, 0));
    hipMemAccessDesc accessDesc{};
    accessDesc.location.type = hipMemLocationTypeDevice;
    accessDesc.location.id = device.deviceId;
    accessDesc.flags = hipMemAccessFlagsProtReadWrite;
    HIP_CHECK(hipMemSetAccess(reservedPtr, alignedBytes, &accessDesc, 1));

    hipMemGenericAllocationHandle_t _allocationHandle = nullptr;
    HIP_CHECK(hipMemCreate(&_allocationHandle, alignedBytes, &allocProp, 0));
    HIP_CHECK(hipMemMap(reservedPtr, alignedBytes, 0, _allocationHandle, 0));

    hipChannelFormatDesc channelDesc = hipCreateChannelDesc<uchar4>();
    hipResourceDesc resDesc{};
    std::memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = hipResourceTypePitch2D;
    resDesc.res.pitch2D.devPtr = reservedPtr;
    resDesc.res.pitch2D.desc = channelDesc;
    resDesc.res.pitch2D.width = imageW;
    resDesc.res.pitch2D.height = imageH;
    resDesc.res.pitch2D.pitchInBytes = pitchBytes;

    hipTextureDesc texDesc{};
    std::memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = hipAddressModeClamp;
    texDesc.addressMode[1] = hipAddressModeClamp;
    texDesc.filterMode = hipFilterModePoint;
    texDesc.readMode = hipReadModeElementType;
    texDesc.normalizedCoords = 0;

    hipTextureObject_t texObj = nullptr;
    HIP_CHECK(hipCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    hipMemGenericAllocationHandle_t allocationHandle = nullptr;
    HIP_CHECK(hipMemCreate(&allocationHandle, alignedBytes, &allocProp, 0));
    HIP_CHECK(hipMemMap(reservedPtr, alignedBytes, 0, allocationHandle, 0));

    const std::size_t tilesPerRow = imageW / tileW;

    for (std::size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (std::size_t tileX = 0; tileX < imageW; tileX += tileW) {
            const std::size_t tileIndex = (tileY / tileH) * tilesPerRow + (tileX / tileW);
            const std::vector<std::uint8_t> tilePixels = makeTilePixels(tileW, tileH, tileIndex);

            HIP_CHECK(hipMemcpy2D(
                static_cast<char*>(reservedPtr) + tileY * pitchBytes + tileX * sizeof(uchar4),
                pitchBytes,
                tilePixels.data(),
                tileW * sizeof(uchar4),
                tileW * sizeof(uchar4),
                tileH,
                hipMemcpyHostToDevice));
        }
    }

    renderTextureToPng(texObj, imageW, imageH, output_png);

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipMemUnmap(reservedPtr, alignedBytes));
    HIP_CHECK(hipMemRelease(_allocationHandle));
    HIP_CHECK(hipMemRelease(allocationHandle));
    HIP_CHECK(hipMemAddressFree(reservedPtr, alignedBytes));
}

static void test_texture_vmm_late_map3(const Device& device, const std::filesystem::path& output_png)
{
    if (!device.virtualMemoryManagementSupported) {
        std::cerr << "test_texture_vmm_late_map skipped: virtual memory management is not supported on this device\n";
        return;
    }

    hipMemAllocationProp allocProp{};
    allocProp.type = hipMemAllocationTypePinned;
    allocProp.requestedHandleType = hipMemHandleTypeNone;
    allocProp.location.type = hipMemLocationTypeDevice;
    allocProp.location.id = device.deviceId;

    std::size_t granularity = 0;
    HIP_CHECK(hipMemGetAllocationGranularity(
        &granularity,
        &allocProp,
        hipMemAllocationGranularityMinimum));

    const std::size_t pitchBytes = device.getAlignedTexturePitchBytes(imageW * sizeof(uchar4));
    const std::size_t imageBytes = pitchBytes * imageH;
    const std::size_t alignedBytes = alignUp(imageBytes, granularity);

    void* reservedPtr = nullptr;
    HIP_CHECK(hipMemAddressReserve(&reservedPtr, alignedBytes, granularity, nullptr, 0));
    hipMemAccessDesc accessDesc{};
    accessDesc.location.type = hipMemLocationTypeDevice;
    accessDesc.location.id = device.deviceId;
    accessDesc.flags = hipMemAccessFlagsProtReadWrite;
    HIP_CHECK(hipMemSetAccess(reservedPtr, granularity, &accessDesc, 1));

    hipMemGenericAllocationHandle_t _allocationHandle = nullptr;
    HIP_CHECK(hipMemCreate(&_allocationHandle, alignedBytes, &allocProp, 0));
    HIP_CHECK(hipMemMap(reservedPtr, alignedBytes, 0, _allocationHandle, 0));

    hipChannelFormatDesc channelDesc = hipCreateChannelDesc<uchar4>();
    hipResourceDesc resDesc{};
    std::memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = hipResourceTypePitch2D;
    resDesc.res.pitch2D.devPtr = reservedPtr;
    resDesc.res.pitch2D.desc = channelDesc;
    resDesc.res.pitch2D.width = imageW;
    resDesc.res.pitch2D.height = imageH;
    resDesc.res.pitch2D.pitchInBytes = pitchBytes;

    hipTextureDesc texDesc{};
    std::memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = hipAddressModeClamp;
    texDesc.addressMode[1] = hipAddressModeClamp;
    texDesc.filterMode = hipFilterModePoint;
    texDesc.readMode = hipReadModeElementType;
    texDesc.normalizedCoords = 0;

    hipTextureObject_t texObj = nullptr;
    HIP_CHECK(hipCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    hipMemGenericAllocationHandle_t allocationHandle = nullptr;
    HIP_CHECK(hipMemCreate(&allocationHandle, alignedBytes, &allocProp, 0));
    HIP_CHECK(hipMemMap(reservedPtr, alignedBytes, 0, allocationHandle, 0));

    const std::size_t tilesPerRow = imageW / tileW;

    for (std::size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (std::size_t tileX = 0; tileX < imageW; tileX += tileW) {
            const std::size_t tileIndex = (tileY / tileH) * tilesPerRow + (tileX / tileW);
            const std::vector<std::uint8_t> tilePixels = makeTilePixels(tileW, tileH, tileIndex);

            HIP_CHECK(hipMemcpy2D(
                static_cast<char*>(reservedPtr) + tileY * pitchBytes + tileX * sizeof(uchar4),
                pitchBytes,
                tilePixels.data(),
                tileW * sizeof(uchar4),
                tileW * sizeof(uchar4),
                tileH,
                hipMemcpyHostToDevice));
        }
    }

    renderTextureToPng(texObj, imageW, imageH, output_png);

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipMemUnmap(reservedPtr, alignedBytes));
    HIP_CHECK(hipMemRelease(_allocationHandle));
    HIP_CHECK(hipMemRelease(allocationHandle));
    HIP_CHECK(hipMemAddressFree(reservedPtr, alignedBytes));
}

int main()
{
    Device device(0);
    test_texture(std::filesystem::current_path() / "test1.png");
    test_texture_vmm(device, std::filesystem::current_path() / "test2.png");
    test_texture_vmm_late_map(device, std::filesystem::current_path() / "test3.png");
    test_texture_vmm_late_map2(device, std::filesystem::current_path() / "test4.png");    
    test_texture_vmm_late_map3(device, std::filesystem::current_path() / "test5.png");
    return 0;
}
