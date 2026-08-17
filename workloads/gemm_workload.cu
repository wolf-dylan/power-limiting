#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <csignal>
#include <sys/prctl.h>
#include <unistd.h>

#define CUDA_CHECK(call) do { \
    cudaError_t status_ = (call); \
    if (status_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status_)); \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t status_ = (call); \
    if (status_ != CUBLAS_STATUS_SUCCESS) \
        throw std::runtime_error("cuBLAS error " + std::to_string(static_cast<int>(status_))); \
} while (0)

struct Options {
    std::string mode;
    int gpu_index = -1;
    double duration = 0;
    int matrix_size = 0;
    std::string precision;
    std::string output;
};

static std::string require_value(int &i, int argc, char **argv) {
    if (++i >= argc) throw std::runtime_error("missing argument value");
    return argv[i];
}

static Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--mode") options.mode = require_value(i, argc, argv);
        else if (key == "--gpu-index") options.gpu_index = std::stoi(require_value(i, argc, argv));
        else if (key == "--duration") options.duration = std::stod(require_value(i, argc, argv));
        else if (key == "--matrix-size") options.matrix_size = std::stoi(require_value(i, argc, argv));
        else if (key == "--precision") options.precision = require_value(i, argc, argv);
        else if (key == "--output") options.output = require_value(i, argc, argv);
        else throw std::runtime_error("unknown argument: " + key);
    }
    if ((options.mode != "cuda" && options.mode != "tensor") || options.gpu_index < 0 ||
        options.duration <= 0 || options.duration > 600 ||
        options.matrix_size < 256 || options.matrix_size > 8192 || options.output.empty() ||
        (options.precision != "fp16" && options.precision != "fp32")) {
        throw std::runtime_error("invalid or incomplete workload arguments");
    }
    return options;
}

template <typename T>
__global__ void initialize_matrix(T *data, size_t count, int seed) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = static_cast<float>((i * 17 + seed) % 101) / 101.0f - 0.5f;
        data[i] = static_cast<T>(value);
    }
}

template <>
__global__ void initialize_matrix<__half>(__half *data, size_t count, int seed) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = static_cast<float>((i * 17 + seed) % 101) / 101.0f - 0.5f;
        data[i] = __float2half(value);
    }
}

static void json_string(std::ostream &out, const std::string &value) {
    out << '"';
    for (char c : value) {
        if (c == '"' || c == '\\') out << '\\';
        out << c;
    }
    out << '"';
}

int main(int argc, char **argv) {
    void *a = nullptr, *b = nullptr;
    float *c = nullptr;
    cublasHandle_t handle = nullptr;
    try {
        // Ensure an orphaned workload cannot continue if the safety controller disappears.
        pid_t original_parent = getppid();
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0)
            throw std::runtime_error("could not install parent-death guard");
        if (getppid() != original_parent)
            throw std::runtime_error("controller disappeared during workload startup");
        Options options = parse_options(argc, argv);
        int visible_devices = 0;
        CUDA_CHECK(cudaGetDeviceCount(&visible_devices));
        if (visible_devices != 1)
            throw std::runtime_error("isolation failure: expected exactly one visible CUDA device");
        CUDA_CHECK(cudaSetDevice(options.gpu_index));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, options.gpu_index));
        CUBLAS_CHECK(cublasCreate(&handle));

        const size_t elements = static_cast<size_t>(options.matrix_size) * options.matrix_size;
        const bool strict_cuda = options.mode == "cuda";
        const bool half_inputs = !strict_cuda && options.precision == "fp16";
        const size_t input_bytes = elements * (half_inputs ? sizeof(__half) : sizeof(float));
        CUDA_CHECK(cudaMalloc(&a, input_bytes));
        CUDA_CHECK(cudaMalloc(&b, input_bytes));
        CUDA_CHECK(cudaMalloc(&c, elements * sizeof(float)));

        int blocks = static_cast<int>((elements + 255) / 256);
        if (half_inputs) {
            initialize_matrix<<<blocks, 256>>>(static_cast<__half *>(a), elements, 3);
            initialize_matrix<<<blocks, 256>>>(static_cast<__half *>(b), elements, 7);
        } else {
            initialize_matrix<<<blocks, 256>>>(static_cast<float *>(a), elements, 3);
            initialize_matrix<<<blocks, 256>>>(static_cast<float *>(b), elements, 7);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(c, 0, elements * sizeof(float)));

        const float alpha = 1.0f, beta = 0.0f;
        cudaDataType_t input_type = half_inputs ? CUDA_R_16F : CUDA_R_32F;
        cublasComputeType_t compute_type = strict_cuda ? CUBLAS_COMPUTE_32F_PEDANTIC :
            (half_inputs ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32);
        cublasGemmAlgo_t algorithm = strict_cuda ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        auto gemm = [&]() {
            CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                options.matrix_size, options.matrix_size, options.matrix_size,
                &alpha, a, input_type, options.matrix_size, b, input_type, options.matrix_size,
                &beta, c, CUDA_R_32F, options.matrix_size, compute_type, algorithm));
        };

        for (int i = 0; i < 5; ++i) gemm();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto started = std::chrono::steady_clock::now();
        size_t iterations = 0;
        float checksum = 0;
        double elapsed = 0;
        do {
            gemm();
            ++iterations;
            if (iterations % 20 == 0) {
                CUDA_CHECK(cudaMemcpy(&checksum, c, sizeof(float), cudaMemcpyDeviceToHost));
                if (!std::isfinite(checksum)) throw std::runtime_error("non-finite GEMM result detected");
            }
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        } while (elapsed < options.duration);
        CUDA_CHECK(cudaDeviceSynchronize());
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        CUDA_CHECK(cudaMemcpy(&checksum, c, sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::isfinite(checksum)) throw std::runtime_error("non-finite final GEMM result detected");
        double operations = static_cast<double>(iterations) * 2.0 * options.matrix_size *
            options.matrix_size * options.matrix_size;

        std::ofstream result(options.output);
        if (!result) throw std::runtime_error("cannot open output file");
        result << std::setprecision(10) << "{\n  \"mode\": "; json_string(result, options.mode);
        result << ",\n  \"gpu_index\": " << options.gpu_index << ",\n  \"device_name\": ";
        json_string(result, properties.name);
        result << ",\n  \"precision\": "; json_string(result, strict_cuda ? "fp32-pedantic" : options.precision);
        result << ",\n  \"matrix_size\": " << options.matrix_size
               << ",\n  \"iterations\": " << iterations
               << ",\n  \"elapsed_seconds\": " << elapsed
               << ",\n  \"tflops\": " << operations / elapsed / 1e12
               << ",\n  \"checksum\": " << checksum << ",\n  \"finite\": true\n}\n";
        std::cout << "completed " << options.mode << ": " << operations / elapsed / 1e12 << " TFLOP/s\n";

        cudaFree(c); cudaFree(b); cudaFree(a); cublasDestroy(handle);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "workload error: " << error.what() << '\n';
        if (c) cudaFree(c); if (b) cudaFree(b); if (a) cudaFree(a);
        if (handle) cublasDestroy(handle);
        return 2;
    }
}
