#include "media/decode/backend.h"

#include "media/decode/orient.h"

#include <windows.h>
#include <objbase.h>
#include <wincodec.h>

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace ninfer::media::decode {
namespace {

class ComApartment {
public:
    ComApartment() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (hr == RPC_E_CHANGED_MODE) {
            // This thread is already STA. WIC still runs there. Do not uninitialize it.
            return;
        }
        if (FAILED(hr)) {
            throw std::runtime_error("failed to initialize COM for image decoding");
        }
        // S_OK and S_FALSE both count as one CoInitializeEx that this call must release.
        owned_ = true;
    }

    ~ComApartment() {
        if (owned_) { CoUninitialize(); }
    }

    ComApartment(const ComApartment&)            = delete;
    ComApartment& operator=(const ComApartment&) = delete;

private:
    bool owned_ = false;
};

template <typename T>
class ComPtr {
public:
    ComPtr() = default;
    ~ComPtr() { reset(); }

    ComPtr(const ComPtr&)            = delete;
    ComPtr& operator=(const ComPtr&) = delete;

    ComPtr(ComPtr&& other) noexcept : pointer_(other.pointer_) { other.pointer_ = nullptr; }

    ComPtr& operator=(ComPtr&& other) noexcept {
        if (this != &other) {
            reset();
            pointer_       = other.pointer_;
            other.pointer_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] T* get() const noexcept { return pointer_; }
    [[nodiscard]] T* operator->() const noexcept { return pointer_; }
    [[nodiscard]] explicit operator bool() const noexcept { return pointer_ != nullptr; }

    T** put() {
        reset();
        return &pointer_;
    }

    void reset() noexcept {
        if (pointer_ != nullptr) { pointer_->Release(); }
        pointer_ = nullptr;
    }

private:
    T* pointer_ = nullptr;
};

struct PropVar {
    PROPVARIANT value{};

    PropVar() { PropVariantInit(&value); }
    ~PropVar() { PropVariantClear(&value); }

    PropVar(const PropVar&)            = delete;
    PropVar& operator=(const PropVar&) = delete;
};

[[noreturn]] void fail_open(HRESULT hr) {
    if (hr == WINCODEC_ERR_COMPONENTNOTFOUND || hr == WINCODEC_ERR_COMPONENTINITIALIZEFAILURE) {
        throw Error(ErrorKind::InvalidInput, "media codec is not supported");
    }
    throw Error(ErrorKind::InvalidInput, "failed to open media");
}

int variant_orientation(const PROPVARIANT& value) {
    unsigned long raw = 0;
    switch (value.vt) {
    case VT_UI1:
        raw = value.bVal;
        break;
    case VT_UI2:
        raw = value.uiVal;
        break;
    case VT_UI4:
        raw = value.ulVal;
        break;
    case VT_I2:
        raw = static_cast<unsigned short>(value.iVal);
        break;
    case VT_I4:
        raw = static_cast<unsigned long>(value.lVal);
        break;
    default:
        return 1;
    }
    return raw >= 1 && raw <= 8 ? static_cast<int>(raw) : 1;
}

int query_orientation(IWICMetadataQueryReader* reader) {
    if (reader == nullptr) { return 1; }
    static constexpr const wchar_t* paths[] = {
        L"/app1/ifd/{ushort=274}",
        L"/ifd/{ushort=274}",
        L"/app1/ifd/exif/{ushort=274}",
        L"/ifd/exif/{ushort=274}",
        L"/xmp/tiff:Orientation",
    };
    for (const wchar_t* path : paths) {
        PropVar property;
        if (FAILED(reader->GetMetadataByName(path, &property.value))) { continue; }
        const int orientation = variant_orientation(property.value);
        if (orientation != 1) { return orientation; }
    }
    return 1;
}

int wic_orientation(IWICBitmapFrameDecode* frame, IWICBitmapDecoder* decoder) {
    ComPtr<IWICMetadataQueryReader> reader;
    if (FAILED(frame->GetMetadataQueryReader(reader.put())) && decoder != nullptr) {
        decoder->GetMetadataQueryReader(reader.put());
    }
    return query_orientation(reader.get());
}

ComPtr<IWICImagingFactory> create_factory() {
    ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory2, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(factory.put()));
    if (FAILED(hr)) {
        hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                              IID_PPV_ARGS(factory.put()));
    }
    if (FAILED(hr) || !factory) {
        throw std::runtime_error("failed to initialize media decoder");
    }
    return factory;
}

struct FrameView {
    UINT width       = 0;
    UINT height      = 0;
    int orientation  = 1;
    IWICBitmapFrameDecode* frame = nullptr;
};

template <typename Callback>
auto with_first_frame(std::span<const std::uint8_t> bytes, const Policy& policy, Callback&& callback)
    -> decltype(callback(static_cast<IWICImagingFactory*>(nullptr), FrameView{})) {
    if (policy.checkpoint) { policy.checkpoint(); }
    if (bytes.size() > std::numeric_limits<DWORD>::max()) {
        throw Error(ErrorKind::InvalidInput, "failed to open media");
    }
    ComApartment apartment;
    ComPtr<IWICImagingFactory> factory = create_factory();
    ComPtr<IWICStream> stream;
    HRESULT hr = factory->CreateStream(stream.put());
    if (FAILED(hr)) { fail_open(hr); }
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(bytes.data()),
                                      static_cast<DWORD>(bytes.size()));
    if (FAILED(hr)) { fail_open(hr); }
    ComPtr<IWICBitmapDecoder> decoder;
    hr = factory->CreateDecoderFromStream(stream.get(), nullptr, WICDecodeMetadataCacheOnLoad,
                                          decoder.put());
    if (FAILED(hr)) { fail_open(hr); }
    UINT frames = 0;
    decoder->GetFrameCount(&frames);
    if (frames == 0) { throw Error(ErrorKind::InvalidInput, "image contains no decoded frame"); }
    ComPtr<IWICBitmapFrameDecode> frame;
    hr = decoder->GetFrame(0, frame.put());
    if (FAILED(hr) || !frame) {
        throw Error(ErrorKind::InvalidInput, "image contains no decoded frame");
    }
    UINT width  = 0;
    UINT height = 0;
    hr          = frame->GetSize(&width, &height);
    if (FAILED(hr) || width == 0 || height == 0 ||
        width > static_cast<UINT>(std::numeric_limits<int>::max()) ||
        height > static_cast<UINT>(std::numeric_limits<int>::max())) {
        throw Error(ErrorKind::InvalidInput, "decoded media dimensions are invalid");
    }
    ensure_frame_geometry(static_cast<int>(width), static_cast<int>(height),
                          policy.max_decoded_pixels);
    int orientation = jpeg_exif_orientation(bytes);
    if (orientation == 1) { orientation = wic_orientation(frame.get(), decoder.get()); }
    FrameView view{
        .width = width, .height = height, .orientation = orientation, .frame = frame.get()};
    return callback(factory.get(), view);
}

ComPtr<IWICFormatConverter> converted_rgba(IWICImagingFactory* factory, IWICBitmapFrameDecode* frame) {
    ComPtr<IWICFormatConverter> converter;
    HRESULT hr = factory->CreateFormatConverter(converter.put());
    if (FAILED(hr)) { throw Error(ErrorKind::InvalidInput, "failed to decode media frame"); }
    hr = converter->Initialize(frame, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr,
                               0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) { throw Error(ErrorKind::InvalidInput, "failed to decode media frame"); }
    return converter;
}

} // namespace

ImageInfo inspect_still_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    return with_first_frame(bytes, policy, [](IWICImagingFactory*, const FrameView& view) {
        return oriented_info(static_cast<int>(view.width), static_cast<int>(view.height),
                             view.orientation);
    });
}

Image decode_still_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    return with_first_frame(bytes, policy, [&](IWICImagingFactory* factory, const FrameView& view) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (view.width > (std::numeric_limits<UINT>::max() / 4U)) {
            throw Error(ErrorKind::InvalidInput, "decoded media dimensions are invalid");
        }
        ComPtr<IWICFormatConverter> converter = converted_rgba(factory, view.frame);
        const UINT stride                    = view.width * 4U;
        std::vector<std::uint8_t> row(stride);
        Image out;
        out.width  = static_cast<int>(view.width);
        out.height = static_cast<int>(view.height);
        out.rgb.resize(static_cast<std::size_t>(view.width) * view.height * 3U);
        for (UINT y = 0; y < view.height; ++y) {
            const WICRect rect{0, static_cast<INT>(y), static_cast<INT>(view.width), 1};
            const HRESULT hr = converter->CopyPixels(&rect, stride, static_cast<UINT>(row.size()),
                                                     row.data());
            if (FAILED(hr)) {
                throw Error(ErrorKind::InvalidInput, "failed to decode media frame");
            }
            std::uint8_t* destination =
                out.rgb.data() + static_cast<std::size_t>(y) * view.width * 3U;
            for (UINT x = 0; x < view.width; ++x) {
                destination[3U * x]       = row[4U * x];
                destination[3U * x + 1U]  = row[4U * x + 1U];
                destination[3U * x + 2U]  = row[4U * x + 2U];
            }
        }
        return apply_orientation(std::move(out), view.orientation);
    });
}

} // namespace ninfer::media::decode
