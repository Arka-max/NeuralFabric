
#pragma once

#include <iostream>
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <limits>
#include <string>
#include <cuda_runtime.h>


inline void checkCuda(cudaError_t error) {

    if (error != cudaSuccess) {

        throw std::runtime_error(
            std::string("CUDA Error: ") +
            cudaGetErrorString(error)
        );
    }
}


class GPUTensor {

private:

    std::vector<size_t> shape;
    std::vector<size_t> strides;

    size_t numel;

    float* device_data = nullptr;


public:

    GPUTensor(
        const std::vector<size_t>& dimensions
    ) {

        shape = dimensions;

        numel = 1;

        for (size_t dim : shape) {

            if (dim == 0) {

                throw std::invalid_argument(
                    "Tensor dimensions must be positive"
                );
            }

            if (numel >
                std::numeric_limits<size_t>::max() / dim) {

                throw std::overflow_error(
                    "Tensor size overflow"
                );
            }

            numel *= dim;
        }

        if (numel >
            std::numeric_limits<size_t>::max()
            / sizeof(float)) {

            throw std::overflow_error(
                "Tensor memory size overflow"
            );
        }


        strides.resize(shape.size());

        size_t stride = 1;

        for (size_t i = shape.size(); i > 0; --i) {

            strides[i - 1] = stride;

            stride *= shape[i - 1];
        }


        checkCuda(
            cudaMalloc(
                (void**)&device_data,
                get_memory_size()
            )
        );
    }


    GPUTensor(const GPUTensor&) = delete;

    GPUTensor& operator=(const GPUTensor&) = delete;


    ~GPUTensor() {

        if (device_data != nullptr) {

            cudaError_t error = cudaFree(device_data);

            if (error != cudaSuccess) {

                std::cerr << "cudaFree failed: "
                          << cudaGetErrorString(error)
                          << std::endl;
            }
        }
    }


    size_t get_numel() const {

        return numel;
    }


    size_t get_memory_size() const {

        return numel * sizeof(float);
    }


    const std::vector<size_t>& get_shape() const {

        return shape;
    }


    const std::vector<size_t>& get_strides() const {

        return strides;
    }


    float* get_device_data() {

        return device_data;
    }


    const float* get_device_data() const {

        return device_data;
    }


    void copy_from_host(
        const std::vector<float>& host_data
    ) {

        if (host_data.size() != numel) {

            throw std::invalid_argument(
                "Host data size does not match tensor size"
            );
        }

        checkCuda(
            cudaMemcpy(
                device_data,
                host_data.data(),
                get_memory_size(),
                cudaMemcpyHostToDevice
            )
        );
    }


    std::vector<float> copy_to_host() const {

        std::vector<float> host_data(numel);

        checkCuda(
            cudaMemcpy(
                host_data.data(),
                device_data,
                get_memory_size(),
                cudaMemcpyDeviceToHost
            )
        );

        return host_data;
    }


    void print_info() const {

        std::cout << "\nShape: ";

        for (size_t dim : shape) {

            std::cout << dim << " ";
        }

        std::cout << "\nStrides: ";

        for (size_t stride : strides) {

            std::cout << stride << " ";
        }

        std::cout << "\nTotal elements: "
                  << numel;

        std::cout << "\nMemory size: "
                  << get_memory_size()
                  << " bytes";

        std::cout << "\nData type: FP32";

        std::cout << "\nDevice: GPU";

        std::cout << "\nDevice pointer: "
                  << static_cast<const void*>(device_data);

        std::cout << std::endl;
    }
};
