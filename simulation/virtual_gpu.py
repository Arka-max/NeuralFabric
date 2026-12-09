import json
import time

"""
class VirtualGPU:

    def __init__(self, gpu_index, total_memory_gib):

        self.gpu_index = gpu_index
        self.name = f"Virtual GPU {gpu_index}"

        self.total_vram = int(total_memory_gib * 1024**3)
        self.used_vram = 0

        self.gpu_utilisation = 0
        self.memory_utilisation = 0

        self.active_requests = 0

    def get_free_memory(self):

        return self.total_vram - self.used_vram

    def get_gpu_info(self):

        return {
            "gpu_index": self.gpu_index,
            "name": self.name,
            "total_vram": self.total_vram,
            "used_vram": self.used_vram,
            "free_vram": self.get_free_memory(),
            "gpu_utilisation": self.gpu_utilisation,
            "memory_utilisation": self.memory_utilisation,
            "active_requests": self.active_requests,
            "simulated": True,
            "timestamp": time.time()
        }


def main():

    gpus = []

    for i in range(4):

        gpu = VirtualGPU(i, 8)

        gpus.append(gpu)

    for gpu in gpus:

        print(json.dumps(gpu.get_gpu_info(), indent=4))


if __name__ == "__main__":
    main()
"""

class VirtualGPU:

    def __init__(self, gpu_index, total_memory_gib):

        self.gpu_index = gpu_index
        self.name = f"Virtual GPU {gpu_index}"

        self.total_vram = int(total_memory_gib * 1024**3)
        self.used_vram = 0

        self.gpu_utilisation = 0
        self.memory_utilisation = 0

        self.active_requests = 0
        self.allocations = {}

    def get_free_memory(self):

        return self.total_vram - self.used_vram

    def allocate_memory(self, request_id, required_memory):

        if required_memory <= 0:
            return False

        if request_id in self.allocations:
            return False

        if required_memory > self.get_free_memory():
            return False

        self.used_vram += required_memory
        self.active_requests += 1

        self.allocations[request_id] = required_memory

        return True

    def release_memory(self, request_id):

        if request_id not in self.allocations:
            return False

        released_memory = self.allocations.pop(request_id)

        self.used_vram -= released_memory
        self.active_requests -= 1

        return True

    def get_gpu_info(self):

        return {
            "gpu_index": self.gpu_index,
            "name": self.name,
            "total_vram": self.total_vram,
            "used_vram": self.used_vram,
            "free_vram": self.get_free_memory(),
            "gpu_utilisation": self.gpu_utilisation,
            "memory_utilisation": self.memory_utilisation,
            "active_requests": self.active_requests,
            "allocations": self.allocations.copy(),
            "simulated": True,
            "timestamp": time.time()
        }


def main():

    gpu = VirtualGPU(0, 8)

    GiB = 1024**3

    print("Initial GPU state:")
    print(json.dumps(gpu.get_gpu_info(), indent=4))

    print("\nAllocating 3 GiB to Request 1:")

    print(gpu.allocate_memory("request_1", 3 * GiB))
    print(json.dumps(gpu.get_gpu_info(), indent=4))

    print("\nAllocating 2 GiB to Request 2:")

    print(gpu.allocate_memory("request_2", 2 * GiB))
    print(json.dumps(gpu.get_gpu_info(), indent=4))

    print("\nAllocating 4 GiB to Request 3:")

    print(gpu.allocate_memory("request_3", 4 * GiB))

    print("\nReleasing Request 1:")

    print(gpu.release_memory("request_1"))
    print(json.dumps(gpu.get_gpu_info(), indent=4))


if __name__ == "__main__":
    main()