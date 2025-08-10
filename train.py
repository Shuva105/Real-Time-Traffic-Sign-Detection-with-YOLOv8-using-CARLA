import os

# Ensure required libraries are installed
os.system("pip install ultralytics") 
os.system("pip install torch torchvision torchaudio")

from ultralytics import YOLO

# Set paths
data_yaml = "data.yaml"  
model = "best444.pt"  # Pre-trained YOLO model. Options: yolov8n.pt, yolov8s.pt, yolov8m.pt, etc.
output_dir = "./runs/train" 


device = "cpu"  # 'mps' for Apple M1/M2 devices

# Initialize and train the model
model = YOLO(model)  # Load the YOLO model
results = model.train(
    data=data_yaml,  # Path to YAML file
    epochs=30,  # Number of epochs to train
    imgsz=640,  # Image size
    batch=16,  # Batch size
    device=device,  # Use the Metal Performance Shaders (MPS) backend
    project=output_dir,  # Save results in this directory
    name="raod_sign_training",  # Name of the experiment
    pretrained=True  # Use pre-trained weights
)

# Save the final model weights
model.export(format="torchscript")

print("Training completed. Model saved in TorchScript format.")
