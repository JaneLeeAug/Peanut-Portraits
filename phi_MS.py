from transformers import AutoProcessor, AutoModelForVision2Seq, AutoModelForCausalLM
from datasets import load_dataset
from PIL import Image
import torch
import json
import io

# 1. 讀取 Hugging Face 數據集
dataset = load_dataset("nlphuji/mscoco_2014_5k_test_image_text_retrieval", split="test")

# 2. 載入 Phi-4 Multimodal 模型與處理器
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained("microsoft/Phi-4-multimodal-instruct")
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-4-multimodal-instruct",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.float16  # 改為 float16
).to(device)


# 3. 初始化存儲結果的字典
predictions = {}

# 4. 逐張圖片生成 caption
for i, example in enumerate(dataset):
    image_bytes = example["image"]
    filename = example["filename"]  # 取得圖片名稱

    # 讀取影像
    image = example["image"].convert("RGB")

    # 處理影像
    inputs = processor(
        images=image, 
        text="User: <|image_1|> Describe the image in detail.\nAssistant:", 
        return_tensors="pt"
    ).to(device)

    # 生成影像描述
    caption_ids = model.generate(
        **inputs, 
        max_new_tokens=100,
        pad_token_id=processor.tokenizer.eos_token_id  # 限制新生成的 token 數，避免生成過長
    )

    caption = processor.batch_decode(caption_ids, skip_special_tokens=True)[0].strip()

    # 去掉前綴
    prefix = "User:  Describe the image in detail.\nAssistant:"
    if caption.startswith(prefix):
        caption = caption[len(prefix):].strip()

    # 存儲結果
    predictions[filename] = caption
    print(caption)

    # 顯示進度
    if (i + 1) % 1 == 0:
        print(f"已處理 {i+1}/{len(dataset)} 張圖片")

# 5. 儲存結果到 JSON 檔案
output_path = "/nfs/nas-6.1/leecc/aiHW1/Phi4_MS_2.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(predictions, f, ensure_ascii=False, indent=4)

print(f"所有圖片的 caption 已儲存至 {output_path}")
