#include <algorithm>
#include <fstream>
#include <iterator>

#include <noa/io/IO.hpp>
#include <noa/io/ImageFile.hpp>

#include "Catch.hpp"
#include "Utils.hpp"

using namespace ::noa::types;
namespace nio = ::noa::io;
namespace fs = std::filesystem;

TEST_CASE("io::ImageFile - TIFF: simple write and read") {
    const Path test_dir = fs::current_path() / "test_TIFFFile";
    fs::remove_all(test_dir);

    const Path file0 = test_dir / "file1.tif";

    using TiffFile = nio::BasicImageFile<nio::ImageFileEncoderTiff>;
    constexpr auto shape = Shape<isize, 4>{3, 1, 64, 65};
    constexpr auto dtype = nio::DataType::I32;

    auto data0 = std::make_unique<i32[]>(static_cast<size_t>(shape.n_elements()));
    for (i32 i{}; auto& e: Span(data0.get(), shape.n_elements()))
        e = i++;

    auto file = TiffFile(file0, {.write = true}, {
        .shape = shape,
        .spacing = {1., 2., 3.},
        .dtype = "i32",
        .compression = nio::Compression::LZW,
        .stats = {.min = -1., .max = 1.},
    });
    file.write_all(Span(data0.get(), file.shape()).as_const());
    file.close();

    file.open(file0, {.read = true});
    REQUIRE(shape == file.shape());
    REQUIRE(dtype == file.dtype());
    REQUIRE((file.is_compressed() and file.compression() == nio::Compression::LZW));
    REQUIRE(file.encoder_name() == "tiff");
    REQUIRE(file.spacing() == Vec{1., 2., 3.});
    REQUIRE((file.stats().min == -1. and file.stats().max == 1.));

    auto data1 = std::make_unique<i32[]>(static_cast<size_t>(shape.n_elements()));
    file.read_all(Span(data1.get(), file.shape()), {.n_threads = 4});

    REQUIRE(test::allclose_abs(data0.get(), data1.get(), shape.n_elements()));

    std::error_code er;
    fs::remove_all(test_dir, er); // silence error
}

TEST_CASE("io::ImageFile - TIFF: complex dtypes") {
    const Path test_dir = fs::current_path() / "test_TIFFFile_complex";
    fs::remove_all(test_dir);
    const Path file0 = test_dir / "file.tif";

    using TiffFile = nio::BasicImageFile<nio::ImageFileEncoderTiff>;
    constexpr auto shape = Shape<isize, 4>{2, 1, 30, 21};
    const auto dtype = GENERATE(nio::DataType::C16, nio::DataType::C32, nio::DataType::C64, nio::DataType::CI16);
    INFO(dtype);

    auto data0 = std::make_unique<c32[]>(static_cast<size_t>(shape.n_elements()));
    for (i32 i{}; auto& e: Span(data0.get(), shape.n_elements())) {
        e = c32{static_cast<f32>(i % 1000), static_cast<f32>(-(i % 700))};
        ++i;
    }

    auto file = TiffFile(file0, {.write = true}, {.shape = shape, .spacing = {1., 1., 1.}, .dtype = dtype});
    file.write_all(Span(data0.get(), file.shape()).as_const());
    file.close();

    file.open(file0, {.read = true});
    REQUIRE(shape == file.shape());
    REQUIRE(dtype == file.dtype());
    auto data1 = std::make_unique<c32[]>(static_cast<size_t>(shape.n_elements()));
    file.read_all(Span(data1.get(), file.shape()));
    REQUIRE(test::allclose_abs(data0.get(), data1.get(), shape.n_elements()));
    file.close();

    std::error_code er;
    fs::remove_all(test_dir, er);
}

TEST_CASE("io::ImageFile - TIFF: resolution without a unit is not a pixel size") {
    const Path test_dir = fs::current_path() / "test_TIFFFile_resolution";
    fs::remove_all(test_dir);
    const Path file0 = test_dir / "file.tif";

    using TiffFile = nio::BasicImageFile<nio::ImageFileEncoderTiff>;
    constexpr auto shape = Shape<isize, 4>{1, 1, 8, 8};
    const auto data = std::make_unique<f32[]>(static_cast<size_t>(shape.n_elements()));
    auto file = TiffFile(file0, {.write = true}, {.shape = shape, .spacing = {1., 2., 3.}, .dtype = "f32"});
    file.write_all(Span(data.get(), shape).as_const());
    file.close();

    // Change ResolutionUnit (tag 296, one u16) from 3 (centimeter) to 1 (none).
    std::string bytes;
    {
        std::ifstream stream(file0, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(stream), {});
    }
    const auto entry = std::string("\x28\x01\x03\x00\x01\x00\x00\x00\x03\x00", 10);
    const auto position = bytes.find(entry);
    REQUIRE(position != std::string::npos);
    bytes[position + 8] = '\x01';
    {
        std::ofstream stream(file0, std::ios::binary | std::ios::trunc);
        stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    file.open(file0, {.read = true});
    REQUIRE(file.spacing() == Vec{0., 0., 0.});
    file.close();

    std::error_code er;
    fs::remove_all(test_dir, er);
}
