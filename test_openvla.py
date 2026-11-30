import torch
from PIL import Image
import numpy as np
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

model_id = "openvla/openvla-7b"

# 1. Configure 4-bit quantization (matched to float16)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# 2. Load processor and quantized model
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)

# 3. Test inference on a dummy image (matched to float16)
dummy_image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
instruction = "move the red bottle to the left side of the table"
prompt = f"In: What action should the robot take to {instruction}?\nOut:"

torch.cuda.reset_peak_memory_stats()
inputs = processor(prompt, dummy_image).to("cuda:0", dtype=torch.float16)

with torch.no_grad():
    action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)

peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

print(f"Predicted 7-DoF Action: {action}")
print(f"Peak VRAM Used: {peak_vram_gb:.2f} GB")