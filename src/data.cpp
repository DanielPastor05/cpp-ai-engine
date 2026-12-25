#include "engine/data.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace engine {
namespace data {

namespace {

// IDX stores its integers big-endian, so they have to be reordered by hand:
// reading them as-is would give nonsense on any x86 or ARM machine.
uint32_t read_be_uint32(std::istream& in, const std::string& path) {
    unsigned char bytes[4];
    in.read(reinterpret_cast<char*>(bytes), 4);
    if (!in) {
        throw std::runtime_error("Truncated IDX file: " + path);
    }
    return (static_cast<uint32_t>(bytes[0]) << 24) | (static_cast<uint32_t>(bytes[1]) << 16) |
           (static_cast<uint32_t>(bytes[2]) << 8) | static_cast<uint32_t>(bytes[3]);
}

std::ifstream open_idx(const std::string& path, uint32_t expected_magic, uint32_t& count,
                       std::vector<uint32_t>& dims) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Could not open: " + path);
    }

    const uint32_t magic = read_be_uint32(in, path);
    if (magic != expected_magic) {
        throw std::runtime_error("'" + path + "' does not have the expected IDX magic (" +
                                 std::to_string(expected_magic) + ", found " +
                                 std::to_string(magic) + ").");
    }

    // The magic number's last byte says how many axes there are
    const uint32_t ndim = magic & 0xFF;
    count = read_be_uint32(in, path);
    dims.clear();
    for (uint32_t d = 1; d < ndim; ++d) {
        dims.push_back(read_be_uint32(in, path));
    }
    return in;
}

// Refuses a header that asks for more than the file holds, before allocating for
// it. The same defence as src/serialize.cpp and for the same reason: a dataset is
// a thing people download, and sixteen bytes should not be able to ask for four
// billion images. `n` is what will be read, not what the header claims, so taking
// a few samples from a truncated download still works.
void require_payload(std::ifstream& in, uint64_t n, uint64_t bytes_each, const std::string& path) {
    const std::streamoff at = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    in.seekg(at, std::ios::beg);
    if (at < 0 || end < at || !in) {
        throw std::runtime_error("Could not measure: " + path);
    }
    const uint64_t available = static_cast<uint64_t>(end - at);
    // No samples would always fit, however large each one claims to be.
    if (n == 0 || bytes_each == 0 || n > available / bytes_each) {
        throw std::runtime_error("'" + path + "' declares " + std::to_string(n) + " samples of " +
                                 std::to_string(bytes_each) + " bytes and only has " +
                                 std::to_string(available) + " bytes of them.");
    }
}

bool file_exists(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return static_cast<bool>(in);
}

}  // namespace

Tensor load_idx_images(const std::string& path, size_t max_samples) {
    uint32_t count = 0;
    std::vector<uint32_t> dims;
    std::ifstream in = open_idx(path, 0x00000803, count, dims);

    if (dims.size() != 2) {
        throw std::runtime_error("Expected 2D images in " + path + ".");
    }
    const size_t height = dims[0];
    const size_t width = dims[1];
    size_t n = count;
    if (max_samples > 0 && max_samples < n) n = max_samples;

    // Two 32-bit factors: the product fits in 64 bits, and once it is known to fit
    // in the file it fits in a size_t too.
    require_payload(in, n, static_cast<uint64_t>(dims[0]) * dims[1], path);
    const size_t pixels = height * width;

    Tensor images({n, 1, height, width}, 0.0f, false);
    std::vector<unsigned char> buffer(pixels);

    for (size_t i = 0; i < n; ++i) {
        in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(pixels));
        if (!in) {
            throw std::runtime_error("Image file truncated at sample " + std::to_string(i) + ": " +
                                     path);
        }
        // Normalised to [0, 1]: with values 0-255 the first layer's gradients
        // would be two orders of magnitude larger than is reasonable.
        float* dst = images.data() + i * pixels;
        for (size_t p = 0; p < pixels; ++p) {
            dst[p] = static_cast<float>(buffer[p]) / 255.0f;
        }
    }
    return images;
}

std::vector<size_t> load_idx_labels(const std::string& path, size_t max_samples) {
    uint32_t count = 0;
    std::vector<uint32_t> dims;
    std::ifstream in = open_idx(path, 0x00000801, count, dims);

    size_t n = count;
    if (max_samples > 0 && max_samples < n) n = max_samples;

    require_payload(in, n, 1, path);

    std::vector<size_t> labels;
    labels.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        unsigned char value = 0;
        in.read(reinterpret_cast<char*>(&value), 1);
        if (!in) {
            throw std::runtime_error("Truncated label file at sample " + std::to_string(i) + ": " +
                                     path);
        }
        labels.push_back(static_cast<size_t>(value));
    }
    return labels;
}

MnistPaths find_mnist(const std::string& directory) {
    MnistPaths paths;

    // The full set, if it has been downloaded
    const std::string full_train_images = directory + "/train-images-idx3-ubyte";
    if (file_exists(full_train_images)) {
        paths.train_images = full_train_images;
        paths.train_labels = directory + "/train-labels-idx1-ubyte";
        paths.test_images = directory + "/t10k-images-idx3-ubyte";
        paths.test_labels = directory + "/t10k-labels-idx1-ubyte";
        paths.full = true;
        return paths;
    }

    // Otherwise, the subset shipped with the repository
    const std::string subset_train = directory + "/subset-train-images-idx3-ubyte";
    if (file_exists(subset_train)) {
        paths.train_images = subset_train;
        paths.train_labels = directory + "/subset-train-labels-idx1-ubyte";
        paths.test_images = directory + "/subset-test-images-idx3-ubyte";
        paths.test_labels = directory + "/subset-test-labels-idx1-ubyte";
        paths.full = false;
        return paths;
    }

    throw std::runtime_error("MNIST not found in '" + directory +
                             "'. Run tools/download_mnist.sh for the full set, or check "
                             "that the repository subset is still there.");
}

Dataset load_mnist_train(const MnistPaths& paths, size_t max_samples) {
    Dataset set;
    set.images = load_idx_images(paths.train_images, max_samples);
    set.labels = load_idx_labels(paths.train_labels, max_samples);
    return set;
}

Dataset load_mnist_test(const MnistPaths& paths, size_t max_samples) {
    Dataset set;
    set.images = load_idx_images(paths.test_images, max_samples);
    set.labels = load_idx_labels(paths.test_labels, max_samples);
    return set;
}

// ---------------------------------------------------------
// Text
// ---------------------------------------------------------

CharVocab::CharVocab(const std::string& corpus) {
    std::vector<bool> seen(256, false);
    for (unsigned char byte : corpus) seen[byte] = true;

    lookup_.assign(256, 0);
    for (size_t byte = 0; byte < 256; ++byte) {
        if (!seen[byte]) continue;
        lookup_[byte] = alphabet_.size();
        alphabet_.push_back(static_cast<char>(byte));
    }
    // Absent bytes point one past the end, so index_of can report them without
    // a second table and without colliding with a real index.
    for (size_t byte = 0; byte < 256; ++byte) {
        if (!seen[byte]) lookup_[byte] = alphabet_.size();
    }
}

std::optional<size_t> CharVocab::index_of(char symbol) const {
    const size_t index = lookup_[static_cast<unsigned char>(symbol)];
    if (index >= alphabet_.size()) return std::nullopt;
    return index;
}

std::vector<size_t> CharVocab::encode(const std::string& text) const {
    std::vector<size_t> out;
    out.reserve(text.size());
    for (char symbol : text) {
        if (const std::optional<size_t> index = index_of(symbol)) out.push_back(*index);
    }
    return out;
}

std::string CharVocab::decode(const std::vector<size_t>& indices) const {
    std::string out;
    out.reserve(indices.size());
    for (size_t index : indices) {
        if (index < alphabet_.size()) out.push_back(alphabet_[index]);
    }
    return out;
}

std::string load_text(const std::vector<std::string>& paths) {
    std::string corpus;
    for (const std::string& path : paths) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "engine: could not read %s; skipping it.\n", path.c_str());
            continue;
        }
        std::ostringstream buffer;
        buffer << in.rdbuf();
        corpus += buffer.str();
        corpus += '\n';
    }
    return corpus;
}

}  // namespace data
}  // namespace engine
