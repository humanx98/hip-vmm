#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ void test_texture(uchar4* pixels, hipTextureObject_t texture, int2 res) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= res.x * res.y) {
        return;
    }

    const uint32_t y = index / res.x;
    const uint32_t x = index % res.x;
    const uchar4 texel = tex2D<uchar4>(texture, static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);

    pixels[index] = {
        texel.x,
        texel.y,
        texel.z,
        texel.w
    };
}
