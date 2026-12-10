
import struct
from pathlib import Path


def generate_weights():

    weights = [
        0.1, 0.2, 0.3,
        0.4, 0.5, 0.6
    ]

    project_root = Path(__file__).resolve().parent.parent

    model_directory = project_root / "models"

    model_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = model_directory / "test_weights.bin"

    with open(file_path, "wb") as file:

        for weight in weights:

            binary_value = struct.pack("<f", weight)

            file.write(binary_value)

    print("Weight file generated successfully")

    print("Weights:", weights)

    print("Total parameters:", len(weights))

    print("File size:", file_path.stat().st_size, "bytes")

    print("File path:", file_path)


if __name__ == "__main__":

    generate_weights()
