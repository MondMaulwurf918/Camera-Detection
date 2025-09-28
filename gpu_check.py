import torch
import sys

print("=== GPU Diagnostic Check ===")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"GPU {i} Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
else:
    print("CUDA is not available. Possible reasons:")
    print("1. PyTorch was installed without CUDA support")
    print("2. NVIDIA GPU drivers are not installed")
    print("3. CUDA toolkit is not installed or incompatible")
    print("4. You have an AMD GPU (requires different setup)")

# Check if we can detect any GPU via other methods
try:
    import subprocess
    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, shell=True)
    if result.returncode == 0:
        print("\nnvidia-smi output:")
        print(result.stdout)
    else:
        print("\nnvidia-smi not found or failed")
except:
    print("\nCould not run nvidia-smi")


if not torch.cuda.is_available():
    print("\n=== Recommendations ===")
    print("To enable GPU support:")
    print("1. Install PyTorch with CUDA support:")
    print("   pip uninstall torch torchvision torchaudio")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("2. Make sure you have NVIDIA GPU drivers installed")
    print("3. Restart your terminal/IDE after installation")
