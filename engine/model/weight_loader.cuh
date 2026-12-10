
#pragma once

#include "../memory/gpu_tensor.cuh"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <limits>


class WeightLoader {

public:

    static void load_weights(
        const std::string& file_path,
        GPUTensor& tensor
    ) {

        // Open file in binary mode
        std::ifstream file(
            file_path,
            std::ios::binary | std::ios::ate
        );


        // Check whether file opened successfully
        if (!file.is_open()) {

            throw std::runtime_error(
                "Unable to open weight file: " +
                file_path
            );
        }


        // Get the file size
        std::streamoff file_size = file.tellg();


        if (file_size < 0) {

            throw std::runtime_error(
                "Unable to determine file size"
            );
        }


        // Calculate expected number of bytes
        size_t expected_size =
            tensor.get_memory_size();


        if (static_cast<unsigned long long>(file_size)
            != expected_size) {

            throw std::runtime_error(
                "Weight file size does not match tensor size"
            );
        }


        // Check stream size limit
        if (expected_size >
            static_cast<size_t>(
                std::numeric_limits<std::streamsize>::max()
            )) {

            throw std::overflow_error(
                "Weight file is too large for a single read"
            );
        }


        // Move cursor back to beginning
        file.seekg(0, std::ios::beg);


        if (!file) {

            throw std::runtime_error(
                "Failed to seek to beginning of file"
            );
        }


        // Allocate temporary CPU memory
        std::vector<float> host_weights(
            tensor.get_numel()
        );


        // Read binary weights into CPU memory
        file.read(
            reinterpret_cast<char*>(
                host_weights.data()
            ),
            static_cast<std::streamsize>(
                expected_size
            )
        );


        if (!file) {

            throw std::runtime_error(
                "Failed to read weight file"
            );
        }


        // Transfer weights to GPU memory
        tensor.copy_from_host(host_weights);


        std::cout
            << "Weights loaded successfully\n";

        std::cout
            << "Parameters loaded: "
            << tensor.get_numel()
            << "\n";

        std::cout
            << "Bytes transferred: "
            << expected_size
            << "\n";
    }
};
