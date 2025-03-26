import os
import json
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline
import torch
from tqdm import tqdm  # 顯示進度條

# 設定資料夾路徑
image_folder = "/nfs/nas-6.1/leecc/aiHW1/me_512"
prompt_file = "/nfs/nas-6.1/leecc/aiHW1/me.json"
output_folder = "/nfs/nas-6.1/leecc/aiHW1/i2i_me"

# 建立輸出資料夾（若不存在）
os.makedirs(output_folder, exist_ok=True)

# 載入 prompts
with open(prompt_file, "r") as f:
    prompts = json.load(f)

# 載入模型
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    use_safetensors=True
).to("cuda")

# 關閉安全過濾器，避免黑圖與錯誤
pipe.safety_checker = lambda images, **kwargs: (images, [False] * len(images))


# 處理所有圖片
# 處理所有圖片
for idx, (filename, prompt) in enumerate(tqdm(prompts.items()), start=1):
    image_path = os.path.join(image_folder, filename)

    if not os.path.exists(image_path):
        print(f"圖片不存在：{image_path}")
        continue

    print(f"處理第 {idx} 張圖片：{filename}")

    # 載入並處理圖片
    init_image = Image.open(image_path).convert("RGB")
    init_image = init_image.resize((512, 512))
    # 生成圖片
    result = pipe(prompt=prompt, image=init_image, strength=0.9, guidance_scale = 7).images[0]

    # 儲存圖片
    save_path = os.path.join(output_folder, filename)
    result.save(save_path)


print("✅ 所有圖片處理完畢！")
'''
from diffusers import StableDiffusionImg2ImgPipeline
import torch
from PIL import Image
import requests
from io import BytesIO

# 使用 Hugging Face 上的權重
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", 
    torch_dtype=torch.float16, 
    use_safetensors=True
).to("cuda")  # 如果你用 CPU，請改成 to("cpu")

# 載入初始圖片
init_image = Image.open("/nfs/nas-6.1/leecc/aiHW1/CeleFaces100_512/000078.jpg").convert("RGB")
init_image = init_image.resize((512, 512))


# 設定 prompt
prompt = "In the style of Snoopy, Peanuts comic strip, colorful cartoon, minimalist line art, big round head, small dot eyes, thick outlines, soft pastel colors, simple and cute, Charles Schulz drawing style.The person in the image appears to be a young adult female with a light skin tone. She has a round face shape with prominent cheekbones and full lips. Her hair is styled in loose waves, and she is wearing a green top. The facial expression is neutral, and the camera angle is a close-up shot from the front."


# 生成圖片
images = pipe(prompt=prompt, image=init_image, strength=0.75, guidance_scale=7.5).images

# 顯示結果
images[0].show()

# 或儲存
images[0].save("result.png")
'''
