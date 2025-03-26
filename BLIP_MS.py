from transformers import BlipProcessor, BlipForConditionalGeneration
from datasets import load_dataset
from PIL import Image
import torch
import json
import io

# 1. 讀取 Hugging Face 數據集
dataset = load_dataset("nlphuji/mscoco_2014_5k_test_image_text_retrieval", split="test", download_mode="force_redownload")

# 2. 載入 BLIP 模型與處理器
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

# 3. 初始化存儲結果的字典
predictions = {}

# 4. 逐張圖片生成 caption
for i, example in enumerate(dataset):
    image_bytes = example["image"]
    filename = example["filename"]  # 取得圖片名稱

    # 讀取影像
    image = example["image"].convert("RGB")

    # 處理影像
    inputs = processor(images=image, return_tensors="pt").to(device)

    # 生成影像描述
    prompt = "A detailed description of the image, including objects, actions, colors, and emotions: "
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

    caption_ids = model.generate(
        **inputs, 
        max_length=200, 
        num_beams=5,
        repetition_penalty=1.2, 
        length_penalty=1.0,
        temperature=0.7, 
        top_k=50,
        top_p=0.9
    )

    caption = processor.batch_decode(caption_ids, skip_special_tokens=True)[0]

    # 存儲結果
    predictions[filename] = caption

    # 顯示進度
    if (i + 1) % 10 == 0:
        print(f"已處理 {i+1}/{len(dataset)} 張圖片")

# 5. 儲存結果到 JSON 檔案
output_path = "/nfs/nas-6.1/leecc/aiHW1/1-1_output/BLIP_MS_papameter_prompt.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(predictions, f, ensure_ascii=False, indent=4)

print(f"所有圖片的 caption 已儲存至 {output_path}")
