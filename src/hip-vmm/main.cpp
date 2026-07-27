#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>

#define HIP_CHECK(expr)                                                     \
    do {                                                                    \
        hipError_t err = (expr);                                            \
        if (err != hipSuccess) {                                            \
            std::cerr << "HIP error: " << hipGetErrorString(err)            \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";     \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

void test1()
{
    constexpr size_t imageW = 1920;
    constexpr size_t imageH = 1080;
    constexpr size_t tileW = imageW / 5;
    constexpr size_t tileH = imageH / 5;
    constexpr size_t channels = 4;

    // RGB8 descriptor
    hipChannelFormatDesc channelDesc{};
    channelDesc.x = 8;
    channelDesc.y = 8;
    channelDesc.z = 8;
    channelDesc.w = 8;
    channelDesc.f = hipChannelFormatKindUnsigned;

    // 1. Створюємо 9x9 texture array
    hipArray_t array = nullptr;
    HIP_CHECK(hipMallocArray(&array, &channelDesc, imageW, imageH, 0));

    // 2. Створюємо texture object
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

    hipTextureObject_t texObj = 0;
    HIP_CHECK(hipCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    std::array<std::uint8_t, tileW* tileH* channels> tilePixels{};
    for (size_t i = 0; i < tileW * tileH; ++i) {
        tilePixels[i * 3 + 0] = 255;
        tilePixels[i * 3 + 1] = 0;
        tilePixels[i * 3 + 2] = 0;
        tilePixels[i * 3 + 3] = 0;
    }

    const size_t srcPitch = tileW * channels;
    const size_t widthBytes = tileW * channels;\

    for (size_t tileY = 0; tileY < imageH; tileY += tileH) {
        for (size_t tileX = 0; tileX < imageW; tileX += tileW) {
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

    HIP_CHECK(hipDestroyTextureObject(texObj));
    HIP_CHECK(hipFreeArray(array));
}

int main()
{
    test1();
    return 0;
}