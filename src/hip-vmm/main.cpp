#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>
#include <print>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

inline static void hipCheck(hipError_t err, bool exitIfError, const char* file, const int line)
{
	if (err != hipSuccess) {
		std::cerr << "HIP error: " << hipGetErrorString(err) << " at " << file << ":" << line << "\n";
		if (exitIfError)
		{
			std::exit(1);
		}
	}
}

#define HIP_CHECK(expr) hipCheck(expr, true, __FILE__, __LINE__)
#define HIP_WARN(expr) hipCheck(expr, false, __FILE__, __LINE__)

class NonCopyble
{
	NonCopyble(const NonCopyble&) = delete;
	NonCopyble& operator=(const NonCopyble&) = delete;

protected:
	NonCopyble() = default;
};

template <typename T>
struct DeviceSpan
{
	T* ptr = nullptr;
	size_t len = 0;

	DeviceSpan() = default;

	explicit DeviceSpan(T* ptr_, size_t len_)
		: ptr(ptr_)
		, len(len_)
	{}

	size_t sizeInBytes() const { return len * sizeof(T); }
};

struct ImageSource : NonCopyble
{
	std::vector<uint8_t> data;
	uint32_t             width = 0;
	uint32_t             height = 0;
	uint32_t			 channels = 0;
};

constexpr uint32_t INVALID_PAGE = ~0;

struct VmmPhysicalPage
{
	hipMemGenericAllocationHandle_t handle = nullptr;
	uint32_t                        virtualPageId = INVALID_PAGE;
};

class VmmPageSystem : NonCopyble
{
public:
	explicit VmmPageSystem(uint32_t maxVirtualPages, uint32_t maxPhysicalPages);
	~VmmPageSystem();
	void                map(uint32_t pageId);
	void                unmap(uint32_t pageId);
	bool                mapped(uint32_t pageId) const { return virtualIdToPhysicalId_.at(pageId) != INVALID_PAGE; }
	DeviceSpan<uint8_t> page(uint32_t pageId) const
	{
		return DeviceSpan<uint8_t>(virtualAddressSpace_.ptr + pageId * pageBytes_, pageBytes_);
	}
	DeviceSpan<uint8_t> virtualAddressSpace() const { return virtualAddressSpace_; }
	size_t              granularity() const { return granularity_; }
	size_t              pageBytes() const { return pageBytes_; }

private:
	uint32_t                     maxVirtualPages_ = 0;
	uint32_t                     maxPhysicalPages_ = 0;
	int                          device_ = 0;
	size_t                       granularity_ = 0;
	size_t                       pageBytes_ = 0;
	hipMemAllocationProp         allocationProp_{};
	std::vector<uint32_t>        virtualIdToPhysicalId_{};
	std::vector<VmmPhysicalPage> physicalPages_{};
	std::vector<uint32_t>        freePhysicalPages_{};
	DeviceSpan<uint8_t>          virtualAddressSpace_{};
};

VmmPageSystem::VmmPageSystem(uint32_t maxVirtualPages, uint32_t maxPhysicalPages)
	: maxVirtualPages_(maxVirtualPages)
	, maxPhysicalPages_(maxPhysicalPages)
{
	HIP_CHECK(hipGetDevice(&device_));
	hipDeviceProp_t prop{};
	HIP_CHECK(hipGetDeviceProperties(&prop, device_));
	std::println("GPU name: {}", prop.name);
	std::println("GPU arch: {}", prop.gcnArchName);

	int vmmSupported = 0;
	HIP_CHECK(hipDeviceGetAttribute(&vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, device_));
	if (vmmSupported == 0)
		throw std::runtime_error("The active HIP device does not support virtual memory management");

	allocationProp_.type = hipMemAllocationTypePinned;
	allocationProp_.location.type = hipMemLocationTypeDevice;
	allocationProp_.location.id = device_;
	HIP_CHECK(hipMemGetAllocationGranularity(&granularity_, &allocationProp_, hipMemAllocationGranularityMinimum));
	if (granularity_ == 0)
		throw std::runtime_error("hipMemAllocationGranularityMinimum is zero");

	pageBytes_ = granularity_;
	virtualAddressSpace_.len = maxVirtualPages_ * pageBytes_;
	HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&virtualAddressSpace_.ptr), virtualAddressSpace_.len,
		granularity_, nullptr, 0));

	virtualIdToPhysicalId_.assign(maxVirtualPages_, INVALID_PAGE);
}

VmmPageSystem::~VmmPageSystem()
{
	for (VmmPhysicalPage& physicalPage : physicalPages_)
	{
		if (physicalPage.virtualPageId != INVALID_PAGE)
		{
			DeviceSpan<uint8_t> virtualPage = page(physicalPage.virtualPageId);
			HIP_WARN(hipMemUnmap(virtualPage.ptr, virtualPage.len));
		}

		HIP_WARN(hipMemRelease(physicalPage.handle));
	}

	if (virtualAddressSpace_.ptr)
		HIP_WARN(hipMemAddressFree(virtualAddressSpace_.ptr, virtualAddressSpace_.len));
}

void VmmPageSystem::map(uint32_t pageId)
{
	if (mapped(pageId))
		return;

	uint32_t physicalPageId = INVALID_PAGE;
	if (freePhysicalPages_.empty())
	{
		if (physicalPages_.size() >= maxPhysicalPages_)
			throw std::runtime_error("Maximum demand physical page count exceeded");

		physicalPageId = static_cast<uint32_t>(physicalPages_.size());
		hipMemGenericAllocationHandle_t handle = nullptr;
		HIP_CHECK(hipMemCreate(&handle, pageBytes_, &allocationProp_, 0));
		physicalPages_.push_back(VmmPhysicalPage{ handle, INVALID_PAGE });
	}
	else
	{
		physicalPageId = freePhysicalPages_.back();
		freePhysicalPages_.pop_back();
	}

	VmmPhysicalPage& physicalPage = physicalPages_.at(physicalPageId);
	DeviceSpan<uint8_t> virtualPage = page(pageId);
	HIP_CHECK(hipMemMap(virtualPage.ptr, virtualPage.len, 0, physicalPage.handle, 0));

	hipMemAccessDesc access{};
	access.location.type = hipMemLocationTypeDevice;
	access.location.id = device_;
	access.flags = hipMemAccessFlagsProtReadWrite;
	HIP_CHECK(hipMemSetAccess(virtualPage.ptr, virtualPage.len, &access, 1));

	virtualIdToPhysicalId_.at(pageId) = physicalPageId;
	physicalPage.virtualPageId = pageId;
}

void VmmPageSystem::unmap(uint32_t pageId)
{
	if (!mapped(pageId))
		return;

	uint32_t            physicalPageId = virtualIdToPhysicalId_[pageId];
	DeviceSpan<uint8_t> virtualPage = page(pageId);
	HIP_CHECK(hipMemUnmap(virtualPage.ptr, virtualPage.len));
	virtualIdToPhysicalId_.at(pageId) = INVALID_PAGE;
	physicalPages_.at(physicalPageId).virtualPageId = INVALID_PAGE;
	freePhysicalPages_.push_back(physicalPageId);
}

void test()
{
	namespace fs = std::filesystem;
	const fs::path inputPath{ R"(C:\my_space\code\hip-vmm\build\debug\vs\src\hip-vmm\ref.png)" };
	//const fs::path inputPath{ R"(C:\my_space\pictures\kakashi.png)" };
	const fs::path outputPath{ "output.png" };
	if (!fs::exists(inputPath))
	{
		std::cerr << "Texture not found: " << inputPath << '\n';
		std::exit(1);
	}

	ImageSource imageSource{};
	{
		int      width = 0;
		int      height = 0;
		int      channels = 0;
		stbi_uc* pixels = stbi_load(inputPath.string().c_str(), &width, &height, &channels, 4);
		imageSource.data.resize(width * height * channels);
		imageSource.width = static_cast<uint32_t>(width);
		imageSource.height = static_cast<uint32_t>(height);
		imageSource.channels = channels;
		std::memcpy(imageSource.data.data(), pixels, imageSource.data.size());
		stbi_image_free(pixels);
	}

	constexpr uint32_t maxVirtualPages = 32 * 1024;
	constexpr uint32_t maxPhysicalPages = 1024;
	VmmPageSystem pageSystem(maxVirtualPages, maxPhysicalPages);

	uint32_t pageId = 0;
	if (!pageSystem.mapped(pageId))
		pageSystem.map(pageId);

	DeviceSpan<uint8_t> page = pageSystem.page(pageId);
	if (page.sizeInBytes() != imageSource.width * imageSource.height * imageSource.channels)
	{
		std::cerr << "The image should fit the whole page " << inputPath << '\n';
		std::exit(1);
	}

	std::vector<uint8_t> pageBuffer;
	pageBuffer.resize(page.sizeInBytes());
	HIP_CHECK(hipMemcpy(page.ptr, imageSource.data.data(), page.sizeInBytes(), hipMemcpyHostToDevice));

	{
		// this code breaks the logic
		// hipMalloc returns the same address as reserved virtual addresses
		void* randomBuffer = nullptr;
		HIP_CHECK(hipMalloc(&randomBuffer, 1024));
		HIP_CHECK(hipMemset(randomBuffer, 0, 1024));
		HIP_CHECK(hipFree(randomBuffer));
	}

	std::vector<uint8_t> output;
	output.resize(page.sizeInBytes());
	HIP_CHECK(hipMemcpy(output.data(), page.ptr, page.sizeInBytes(), hipMemcpyDeviceToHost));

	if (stbi_write_png(outputPath.string().c_str(), imageSource.width, imageSource.height, imageSource.channels, output.data(), (imageSource.width * imageSource.channels)) == 0)
		throw std::runtime_error("Failed to save output PNG");
}

int main()
{
	test();
	return 0;
}
