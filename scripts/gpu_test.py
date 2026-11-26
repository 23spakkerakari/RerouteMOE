import torch

print("Torch version: ", torch.__version__)
print("CUDA Available: ", torch.cuda.is_available())
print("Number of CUDA devices: ", torch.cuda.device_count())

if torch.cuda.is_available():
    print("Number of GPUs: ", torch.cuda_device_count())

    for i in range(torch.cuda.device_count()):
        print("Number of GPUs:", torch.cuda.device_count())

        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

            x = torch.rand(1000, 1000, device=f"cuda:{i}")
            y = torch.rand(1000, 1000, device=f"cuda:{i}")

            z = x @ y

            print(f"GPU {i} computation successful!")