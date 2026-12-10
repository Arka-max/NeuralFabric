
#include "gpu_tensor.cuh"

using namespace std;


int main() {

    try {

        GPUTensor tensor({2, 3});

        tensor.print_info();

        vector<float> input = {

            1.0f, 2.0f, 3.0f,
            4.0f, 5.0f, 6.0f
        };

        tensor.copy_from_host(input);

        vector<float> output =
            tensor.copy_to_host();

        cout << "\nRetrieved GPU data: ";

        for (float value : output) {

            cout << value << " ";
        }

        cout << endl;

        if (input == output) {

            cout << "TEST PASSED\n";

        } else {

            cout << "TEST FAILED\n";

            return 1;
        }

    } catch (const exception& error) {

        cerr << error.what() << endl;

        return 1;
    }

    return 0;
}
