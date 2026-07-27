#include <hip/hip_runtime.h>
#include <stdint.h>

using u8 = std::uint8_t;
using u32 = std::uint32_t;
struct rgba8 {
    u8 r, g, b, a;
};

extern "C" __global__ void test_texture(rgba8* pixels, hipTextureObject_t texture, int2 res) {
    const u32 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= res.x * res.y) {
        return;
    }

    const u32 y = index / res.x;
    const u32 x = index % res.x;
    const uchar4 texel = tex2D<uchar4>(texture, static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);

    pixels[index] = {
        texel.x,
        texel.y,
        texel.z,
        texel.w
    };
}
