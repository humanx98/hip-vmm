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

static void test1()
{
    constexpr std::size_t imageW = 1920;
    constexpr std::size_t imageH = 1080;
    constexpr std::size_t tileW = imageW / 5;
    constexpr std::size_t tileH = imageH / 5;
    constexpr std::size_t channels = 4;

    std::mt19937 rng{std::random_device{}()};
    std::uniform_int_distribution<int> colorDist(0, 255);

    hipChannelFormatDesc channelDesc{};
    channelDesc.x = 8;
    channelDesc.y = 8;
    channelDesc.z = 8;
    channelDesc.w = 8;
    channelDesc.f = hipChannelFormatKindUnsigned;

    hipArray_t array = nullptr;
    hipTextureObject_t texObj = 0;
    hipModule_t module = nullptr;
    hipFunction_t kernel = nullptr;
    rgba8* devicePixels = nullptr;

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

    std::vector<std::uint8_t> tilePixels(tileW * tileH * channels);
    const std::size_t srcPitch = tileW * channels;
    const std::size_t widthBytes = tileW * channels;

    for (std::size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (std::size_t tileX = 0; tileX < imageW; tileX += tileW) {
            const std::uint8_t r = static_cast<std::uint8_t>(colorDist(rng));
            const std::uint8_t g = static_cast<std::uint8_t>(colorDist(rng));
            const std::uint8_t b = static_cast<std::uint8_t>(colorDist(rng));

            for (std::size_t i = 0; i < tileW * tileH; ++i) {
                tilePixels[i * channels + 0] = r;
                tilePixels[i * channels + 1] = g;
                tilePixels[i * channels + 2] = b;
                tilePixels[i * channels + 3] = 255;
            }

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

    HIP_CHECK(hipModuleLoad(&module, "main.hipfb"));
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

    const std::filesystem::path outputPath = std::filesystem::current_path() / "output.png";
    const int writeOk = stbi_write_png(
        outputPath.string().c_str(),
        static_cast<int>(imageW),
        static_cast<int>(imageH),
        static_cast<int>(channels),
        hostPixels.data(),
        static_cast<int>(imageW * sizeof(rgba8)));
    if (writeOk == 0) {
        std::cerr << "Failed to write PNG: " << outputPath << "\n";
        std::exit(1);
    }

    HIP_CHECK(hipFree(devicePixels));
    HIP_CHECK(hipModuleUnload(module));
    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipFreeArray(array));
}

int main()
{
    test1();
    return 0;
}
