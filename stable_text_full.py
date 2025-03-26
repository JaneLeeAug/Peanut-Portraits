import json
import torch
from diffusers import DiffusionPipeline
from PIL import Image
import os
from torch import Generator


# 讀取 JSON 檔案
with open("/nfs/nas-6.1/leecc/aiHW1/Phi4_CeleFaces100_3_2_snoopy_5.json", "r") as f:
    prompts = json.load(f)

# 載入模型

pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-3-medium-diffusers",
    torch_dtype=torch.float16,
    use_safetensors=True,
    variant="fp16"
)
pipe.to("cuda:1")  # 如果你用的是 M 系列 Mac，改成 "mps"

# 建立輸出資料夾
output_dir = "/nfs/nas-6.1/leecc/aiHW1/snoopy_new_json3_2_5_r4/"
os.makedirs(output_dir, exist_ok=True)

# 計算總數
total = len(prompts)
'''
negative_prompt = (
    "realistic, photo, 3D render, blurry, ugly, deformed, black and whiteㄝ"
)

negative_prompt = (
    "realistic, photo, 3D render, blurry, ugly, deformed, black and white, refined, high detail, high quality, masterpiece, sharp focus,"
)
negative_prompt = (
    "realistic, photo, 3D render, blurry, ugly, deformed, black and white, refined, high detail, high quality, masterpiece, sharp focus,"
)
'''
negative_prompt = (
    "realistic, photo, 3D render, blurry, ugly, deformed, Grayscale, black and white, refined, high detail, high quality, masterpiece, sharp focus, 80s American comics"
)


# 批次產圖
for idx, (filename, prompt) in enumerate(prompts.items(), start=1):
    print(f"[{idx}/{total}] 正在產生圖片：{filename}")
    
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        guidance_scale=9.0,
        num_inference_steps=40,
        height=512,
        width=512,
        generator=Generator(device="cuda").manual_seed(42),
    ).images[0]

    # 確保圖片是 RGB 模式（JPEG 不支援透明）
    if image.mode != "RGB":
        image = image.convert("RGB")

    # 儲存成 .jpg
    base_name = os.path.splitext(filename)[0]
    output_path = os.path.join(output_dir, f"{base_name}.jpg")
    image.save(output_path, format="JPEG", quality=95)

print("✅ 所有 JPG 圖片已成功產生！")
