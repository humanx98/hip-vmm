#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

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

struct rgba8 {
    std::uint8_t r;
    std::uint8_t g;
    std::uint8_t b;
    std::uint8_t a;
};

static std::filesystem::path getDeviceModulePath()
{
    return "main.hipfb";
}

static void writePng(
    const std::filesystem::path& outputPath,
    const std::vector<rgba8>& hostPixels,
    std::size_t imageW,
    std::size_t imageH)
{
    const int writeOk = stbi_write_png(
        outputPath.string().c_str(),
        static_cast<int>(imageW),
        static_cast<int>(imageH),
        4,
        hostPixels.data(),
        static_cast<int>(imageW * sizeof(rgba8)));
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

static void renderTextureToPng(
    hipTextureObject_t texObj,
    std::size_t imageW,
    std::size_t imageH,
    const std::filesystem::path& outputPath)
{
    hipModule_t module = nullptr;
    hipFunction_t kernel = nullptr;
    rgba8* devicePixels = nullptr;

    HIP_CHECK(hipModuleLoad(&module, getDeviceModulePath().string().c_str()));
    HIP_CHECK(hipModuleGetFunction(&kernel, module, "test_texture"));

    const std::size_t pixelCount = imageW * imageH;
    std::vector<rgba8> hostPixels(pixelCount);
    HIP_CHECK(hipMalloc(&devicePixels, pixelCount * sizeof(rgba8)));

    int2 res = make_int2(static_cast<int>(imageW), static_cast<int>(imageH));
    void* kernelArgs[] = { &devicePixels, &texObj, &res };

    constexpr std::uint32_t blockSize = 256;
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
        hostPixels.size() * sizeof(rgba8),
        hipMemcpyDeviceToHost));

    writePng(outputPath, hostPixels, imageW, imageH);

    std::cout
        << "saved: " << outputPath << "\n"
        << "first pixel: "
        << static_cast<int>(hostPixels[0].r) << ", "
        << static_cast<int>(hostPixels[0].g) << ", "
        << static_cast<int>(hostPixels[0].b) << ", "
        << static_cast<int>(hostPixels[0].a) << "\n";

    HIP_CHECK(hipFree(devicePixels));
    HIP_CHECK(hipModuleUnload(module));
}

static void test1()
{
    constexpr std::size_t imageW = 1920;
    constexpr std::size_t imageH = 1080;
    constexpr std::size_t tileW = imageW / 5;
    constexpr std::size_t tileH = imageH / 5;
    constexpr std::size_t channels = 4;

    hipChannelFormatDesc channelDesc{};
    channelDesc.x = 8;
    channelDesc.y = 8;
    channelDesc.z = 8;
    channelDesc.w = 8;
    channelDesc.f = hipChannelFormatKindUnsigned;

    hipArray_t array = nullptr;
    hipTextureObject_t texObj = 0;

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

    renderTextureToPng(
        texObj,
        imageW,
        imageH,
        std::filesystem::current_path() / "output-test1.png");

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipFreeArray(array));
}

static void test2()
{
    constexpr std::size_t imageW = 1920;
    constexpr std::size_t imageH = 1080;
    constexpr std::size_t tileW = imageW / 5;
    constexpr std::size_t tileH = imageH / 5;

    int device = 0;
    HIP_CHECK(hipGetDevice(&device));

    int vmmSupported = 0;
    HIP_CHECK(hipDeviceGetAttribute(
        &vmmSupported,
        hipDeviceAttributeVirtualMemoryManagementSupported,
        device));
    if (vmmSupported == 0) {
        std::cerr << "test2 skipped: virtual memory management is not supported on this device\n";
        return;
    }

    hipChannelFormatDesc channelDesc{};
    channelDesc.x = 8;
    channelDesc.y = 8;
    channelDesc.z = 8;
    channelDesc.w = 8;
    channelDesc.f = hipChannelFormatKindUnsigned;

    hipMemAllocationProp allocProp{};
    allocProp.type = hipMemAllocationTypePinned;
    allocProp.requestedHandleType = hipMemHandleTypeNone;
    allocProp.location.type = hipMemLocationTypeDevice;
    allocProp.location.id = device;

    std::size_t granularity = 0;
    HIP_CHECK(hipMemGetAllocationGranularity(
        &granularity,
        &allocProp,
        hipMemAllocationGranularityMinimum));

    const std::size_t pitchBytes = imageW * sizeof(rgba8);
    const std::size_t imageBytes = pitchBytes * imageH;
    const std::size_t alignedBytes =
        ((imageBytes + granularity - 1) / granularity) * granularity;

    void* reservedPtr = nullptr;
    hipMemGenericAllocationHandle_t allocationHandle = nullptr;
    hipTextureObject_t texObj = 0;

    HIP_CHECK(hipMemAddressReserve(&reservedPtr, alignedBytes, granularity, nullptr, 0));
    HIP_CHECK(hipMemCreate(&allocationHandle, alignedBytes, &allocProp, 0));
    HIP_CHECK(hipMemMap(reservedPtr, alignedBytes, 0, allocationHandle, 0));

    hipMemAccessDesc accessDesc{};
    accessDesc.location.type = hipMemLocationTypeDevice;
    accessDesc.location.id = device;
    accessDesc.flags = hipMemAccessFlagsProtReadWrite;
    HIP_CHECK(hipMemSetAccess(reservedPtr, alignedBytes, &accessDesc, 1));

    const std::size_t tilesPerRow = imageW / tileW;

    for (std::size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (std::size_t tileX = 0; tileX < imageW; tileX += tileW) {
            const std::size_t tileIndex = (tileY / tileH) * tilesPerRow + (tileX / tileW);
            const std::vector<std::uint8_t> tilePixels = makeTilePixels(tileW, tileH, tileIndex);

            HIP_CHECK(hipMemcpy2D(
                static_cast<char*>(reservedPtr) + tileY * pitchBytes + tileX * sizeof(rgba8),
                pitchBytes,
                tilePixels.data(),
                tileW * sizeof(rgba8),
                tileW * sizeof(rgba8),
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

    HIP_CHECK(hipCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    renderTextureToPng(
        texObj,
        imageW,
        imageH,
        std::filesystem::current_path() / "output-test2.png");

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipMemUnmap(reservedPtr, alignedBytes));
    HIP_CHECK(hipMemRelease(allocationHandle));
    HIP_CHECK(hipMemAddressFree(reservedPtr, alignedBytes));
}

int main()
{
    test1();
    test2();
    return 0;
}
