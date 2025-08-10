# import time
# from ultralytics import YOLO

# # Paths
# model_path = "best4c2.pt"  # Path to your trained model
# data_yaml = "data.yaml"  # Path to your dataset YAML file

# # Initialize variables for timing
# start_time = time.time()

# # Load the YOLO model and record model read time
# model_load_start = time.time()
# model = YOLO(model_path)  # Load the trained YOLOv8 model
# model.to('mps')
# model_read_time = time.time() - model_load_start

# # Evaluate the model on validation data
# eval_start = time.time()
# metrics = model.val(data=data_yaml, split="val")  # Evaluate on the validation split
# eval_time = time.time() - eval_start

# # Extract metrics
# precision = metrics.box.p.mean()  # Mean precision
# recall = metrics.box.r.mean()     # Mean recall
# f1_score = metrics.box.f1.mean()  # Mean F1 score
# map_50 = metrics.box.map50        # mAP@0.5
# map_50_95 = metrics.box.map       # mAP@0.5:0.95

# # Program run time
# total_runtime = time.time() - start_time

# # Print results
# print(f"Precision: {precision:.4f}")
# print(f"Recall: {recall:.4f}")
# print(f"F1 Score: {f1_score:.4f}")
# print(f"mAP@0.5: {map_50:.4f}")
# print(f"mAP@0.5:0.95: {map_50_95:.4f}")
# print(f"Model read time: {model_read_time:.2f} seconds")
# print(f"Evaluation time: {eval_time:.2f} seconds")
# print(f"Total program run time: {total_runtime:.2f} seconds")



from ultralytics import YOLO
import psutil, time, threading, torch, pynvml

if __name__ == "__main__":
    # Initialize NVIDIA Management Library (for GPU monitoring)
    # pynvml.nvmlInit()
    # gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)  # Assuming single GPU (index 0)

    # start_time = time.time()
    model = YOLO("best444.pt")

    # Function to monitor system resources
    def monitor_resources(interval=1):
        """Monitors CPU, RAM, GPU usage, and Power consumption."""
        process = psutil.Process()

        while True:
            # CPU and RAM usage
            cpu_usage = process.cpu_percent(interval=interval)
            memory_usage = process.memory_info().rss / (1024 * 1024)  # Convert bytes to MB
            total_memory = psutil.virtual_memory().total / (1024 * 1024)  # Total system RAM in MB
            memory_percentage = (memory_usage / total_memory) * 100  # Memory usage %

            # # GPU usage (if available)
            # if torch.cuda.is_available():
            #     gpu_utilization = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu  # GPU usage in %
            #     gpu_memory_usage = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / (1024 * 1024)  # GPU memory in MB
            #     gpu_memory_total = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle).total / (1024 * 1024)  # Total GPU memory in MB
            #     gpu_memory_percentage = (gpu_memory_usage / gpu_memory_total) * 100  # GPU memory usage %
            #     gpu_power_usage = pynvml.nvmlDeviceGetPowerUsage(gpu_handle) / 1000  # GPU power in Watts (convert mW to W)
            # else:
            #     gpu_utilization, gpu_memory_usage, gpu_memory_percentage, gpu_power_usage = 0, 0, 0, 0

            print(f"[MONITOR] CPU: {cpu_usage:.2f}% | RAM: {memory_usage:.2f}MB ({memory_percentage:.2f}%) | ")

            time.sleep(interval)

    # Start monitoring in a separate thread
    monitor_thread = threading.Thread(target=monitor_resources, daemon=True)
    monitor_thread.start()

    device = "cpu" #if torch.cuda.is_available() else "cpu"
    metrics = model.val(
        data="model_classes.yaml",
        device=device
    )

    # Extract precision, recall, and F1-score
    precision = metrics.box.p.mean()
    recall = metrics.box.r.mean()
    f1_score = metrics.box.f1.mean()
    map_50 = metrics.box.map50
    map_75 = metrics.box.map75
    map_50_95 = metrics.box.map

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1_score:.4f}")

    print(f"mAP50: {map_50:.4f}")
    print(f"mAP75: {map_75:.4f}")
    print(f"mAP50-95: {map_50_95:.4f}")

    # print("Program Execution Time in seconds: ", round(time.time() - start_time, 2))
