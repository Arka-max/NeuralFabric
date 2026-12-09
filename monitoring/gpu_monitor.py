import pynvml
import json
import time

"""""
 def main():
    pynvml.nvmlInit()

    try:
        device_count = pynvml.nvmlDeviceGetCount()

        print("Total GPUs:", device_count)

        handle=pynvml.nvmlDeviceGetHandleByIndex(0)  # Get handle for the first GPU

        name = pynvml.nvmlDeviceGetName(handle)

        print("GPU Name:", name)
    finally:
        pynvml.nvmlShutdown()

if __name__ == "__main__":
    main()
"""

"""
def main():
    pynvml.nvmlInit()

    try:
        device_count = pynvml.nvmlDeviceGetCount()

        print("Total GPUs:", device_count)

        for i in range(device_count):

            handle = pynvml.nvmlDeviceGetHandleByIndex(i)

            name = pynvml.nvmlDeviceGetName(handle)

            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)

            utilisation = pynvml.nvmlDeviceGetUtilizationRates(handle)

            temperature = pynvml.nvmlDeviceGetTemperature(
                handle,
                pynvml.NVML_TEMPERATURE_GPU
            )

            print("\nGPU Index:", i)
            print("GPU Name:", name)

            print("Total VRAM:", memory.total / 1024**3, "GiB")
            print("Used VRAM:", memory.used / 1024**3, "GiB")
            print("Free VRAM:", memory.free / 1024**3, "GiB")

            print("GPU Utilisation:", utilisation.gpu, "%")
            print("Memory Utilisation:", utilisation.memory, "%")

            print("Temperature:", temperature, "C")

    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
"""


class GPUMonitor:

    def __init__(self):
        pynvml.nvmlInit()
        self.device_count = pynvml.nvmlDeviceGetCount()

    def get_gpu_info(self, index):

        handle = pynvml.nvmlDeviceGetHandleByIndex(index)

        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)

        utilisation = pynvml.nvmlDeviceGetUtilizationRates(handle)

        temperature = pynvml.nvmlDeviceGetTemperature(
            handle,
            pynvml.NVML_TEMPERATURE_GPU
        )

        gpu_info = {
            "gpu_index": index,
            "name": pynvml.nvmlDeviceGetName(handle),
            "total_vram": memory.total,
            "used_vram": memory.used,
            "free_vram": memory.free,
            "gpu_utilisation": utilisation.gpu,
            "memory_utilisation": utilisation.memory,
            "temperature": temperature,
            "timestamp": time.time()
        }

        return gpu_info

    def get_all_gpus(self):

        gpus = []

        for i in range(self.device_count):
            gpus.append(self.get_gpu_info(i))

        return gpus

    def shutdown(self):
        pynvml.nvmlShutdown()

"""
def main():

    monitor = GPUMonitor()

    try:
        gpus = monitor.get_all_gpus()
        print(json.dumps(gpus, indent=4))

    finally:
        monitor.shutdown()


if __name__ == "__main__":
    main()
"""
def main():

    monitor = GPUMonitor()

    try:
        while True:

            gpus = monitor.get_all_gpus()

            print(json.dumps(gpus, indent=4))

            time.sleep(2)

    except KeyboardInterrupt:
        print("\nGPU monitoring stopped.")

    finally:
        monitor.shutdown()


if __name__ == "__main__":
    main()