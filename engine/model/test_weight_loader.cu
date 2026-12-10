
#include "weight_loader.cuh"

#include <iostream>
#include <vector>
#include <cmath>

using namespace std;


int main() {

    try {

        // Allocate memory for pretrained weights
        GPUTensor weights({2, 3});


        // Load numerical weights from SSD
        WeightLoader::load_weights(

            "models/test_weights.bin",

            weights
        );


        // Display tensor metadata
        weights.print_info();


        // Retrieve GPU weights for verification
        vector<float> output =
            weights.copy_to_host();


        cout << "\nLoaded weight matrix:\n";

        for (size_t row = 0; row < 2; row++) {

            for (size_t col = 0; col < 3; col++) {

                cout << output[row * 3 + col]
                     << " ";
            }

            cout << endl;
        }


        // Expected numerical values
        vector<float> expected = {

            0.1f, 0.2f, 0.3f,

            0.4f, 0.5f, 0.6f
        };


        bool correct = true;

        for (size_t i = 0; i < output.size(); i++) {

            if (!isfinite(output[i]) ||
                fabs(output[i] - expected[i]) > 1e-6f) {

                correct = false;

                break;
            }
        }


        if (correct) {

            cout << "\nTEST PASSED: "
                 << "Model weights loaded into GPU memory\n";

        } else {

            cout << "\nTEST FAILED\n";

            return 1;
        }

    } catch (const exception& error) {

        cerr << error.what() << endl;

        return 1;
    }

    return 0;
}
