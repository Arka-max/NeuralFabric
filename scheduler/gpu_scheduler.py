"""
from simulation.virtual_gpu import VirtualGPU
import json


class GPUScheduler:

    def __init__(self, gpus):
        self.gpus = gpus

    def select_gpu(self, required_memory):

        eligible_gpus = []

        for gpu in self.gpus:

            if gpu.get_free_memory() >= required_memory:
                eligible_gpus.append(gpu)

        if not eligible_gpus:
            return None

        selected_gpu = max(
            eligible_gpus,
            key=lambda gpu: gpu.get_free_memory()
        )

        return selected_gpu

    def schedule_request(self, request_id, required_memory):

        if required_memory <= 0:
            return False

        for gpu in self.gpus:
            if request_id in gpu.allocations:
                print(f"{request_id}: Already scheduled")
                return False

        gpu = self.select_gpu(required_memory)

        if gpu is None:
            print(f"{request_id}: No available GPU")
            return False

        success = gpu.allocate_memory(
            request_id,
            required_memory
        )

        if success:
            print(f"{request_id} assigned to {gpu.name}")

        return success

    def display_gpu_status(self):

        for gpu in self.gpus:

            print(json.dumps(
                gpu.get_gpu_info(),
                indent=4
            ))


def main():

    GiB = 1024**3

    gpus = []

    for i in range(4):
        gpus.append(VirtualGPU(i, 8))

    scheduler = GPUScheduler(gpus)

    scheduler.schedule_request("agent_1", 3 * GiB)
    scheduler.schedule_request("agent_2", 4 * GiB)
    scheduler.schedule_request("agent_3", 2 * GiB)
    scheduler.schedule_request("agent_4", 6 * GiB)
    scheduler.schedule_request("agent_5", 3 * GiB)
    scheduler.schedule_request("agent_6", 7 * GiB)

    print("\nFinal GPU status:")

    scheduler.display_gpu_status()


if __name__ == "__main__":
    main()

"""

from simulation.virtual_gpu import VirtualGPU
import json


class GPUScheduler:

    def __init__(self, gpus):
        self.gpus = gpus
        self.waiting_queue = []

    def select_gpu(self, required_memory):

        eligible_gpus = []

        for gpu in self.gpus:

            if gpu.get_free_memory() >= required_memory:
                eligible_gpus.append(gpu)

        if not eligible_gpus:
            return None

        return max(
            eligible_gpus,
            key=lambda gpu: gpu.get_free_memory()
        )

    def schedule_request(self, request_id, required_memory):

        if required_memory <= 0:
            return False

        for gpu in self.gpus:

            if request_id in gpu.allocations:
                return False

        for request in self.waiting_queue:

            if request["request_id"] == request_id:
                return False

        max_capacity = max(
            gpu.total_vram for gpu in self.gpus
        )

        if required_memory > max_capacity:

            print(f"{request_id}: Exceeds GPU capacity")
            return False

        gpu = self.select_gpu(required_memory)

        if gpu is None:

            self.waiting_queue.append({
                "request_id": request_id,
                "required_memory": required_memory
            })

            print(f"{request_id}: Added to waiting queue")

            return False

        success = gpu.allocate_memory(
            request_id,
            required_memory
        )

        if success:
            print(f"{request_id} assigned to {gpu.name}")

        return success

    def process_waiting_queue(self):

        remaining_requests = []

        for request in self.waiting_queue:

            gpu = self.select_gpu(
                request["required_memory"]
            )

            if gpu is None:

                remaining_requests.append(request)
                continue

            success = gpu.allocate_memory(
                request["request_id"],
                request["required_memory"]
            )

            if success:

                print(
                    f'{request["request_id"]} '
                    f'moved from queue to {gpu.name}'
                )

            else:
                remaining_requests.append(request)

        self.waiting_queue = remaining_requests

    def complete_request(self, request_id):

        for gpu in self.gpus:

            if request_id in gpu.allocations:

                gpu.release_memory(request_id)

                print(
                    f"{request_id} completed on {gpu.name}"
                )

                self.process_waiting_queue()

                return True

        return False

    def display_gpu_status(self):

        for gpu in self.gpus:

            print(json.dumps(
                gpu.get_gpu_info(),
                indent=4
            ))

    def display_waiting_queue(self):

        print("\nWaiting queue:")

        print(json.dumps(
            self.waiting_queue,
            indent=4
        ))


def main():

    GiB = 1024**3

    gpus = []

    for i in range(4):
        gpus.append(VirtualGPU(i, 8))

    scheduler = GPUScheduler(gpus)

    scheduler.schedule_request("agent_1", 3 * GiB)
    scheduler.schedule_request("agent_2", 4 * GiB)
    scheduler.schedule_request("agent_3", 2 * GiB)
    scheduler.schedule_request("agent_4", 6 * GiB)
    scheduler.schedule_request("agent_5", 3 * GiB)
    scheduler.schedule_request("agent_6", 7 * GiB)

    scheduler.display_waiting_queue()

    print("\nCompleting Agent 4:")

    scheduler.complete_request("agent_4")

    scheduler.display_waiting_queue()

    print("\nFinal GPU status:")

    scheduler.display_gpu_status()


if __name__ == "__main__":
    main()