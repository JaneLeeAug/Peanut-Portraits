import json

# 讀取原始 JSON
with open("/nfs/nas-6.1/leecc/aiHW1/Phi4_CeleFaces100_3_2.json", "r") as f:
    data = json.load(f)

# 風格描述前綴
'''
style_prefix = (
    "A cartoon portrait in Peanuts comic style, inspired by Charles Schulz. "
    "Simplified face features, dot eyes, minimal shading, comic strip style. "
)

style_prefix = (
    "In the style of Snoopy, Peanuts comic strip, black and white cartoon, "
    "minimalist line art, big round head, small dot eyes, thick outlines, simple and cute, "
    "Charles Schulz drawing style. "
)


style_prefix = (
    " In the style of Snoopy, Peanuts comic strip, colorful cartoon, "
    "minimalist line art, big round head, small dot eyes, thick outlines, "
    "soft pastel colors, simple and cute, Charles Schulz drawing style."
)

style_prefix = (
    "Transform this photo into a cartoon illustration in the style of Peanuts by Charles M. Schulz." 
    "Use clean black line art, flat pastel colors, minimal shading. Keep the character design simple and expressive, with large heads, dot eyes, and small noses." 
    "Background should be minimal, with soft colors and empty space. Overall style should be warm, nostalgic, and charming, just like a classic Snoopy comic strip."
)

style_prefix = (
    "In the style of Snoopy from the Peanuts comic strip, drawn in the style of Charles Schulz. "
    "Minimalist cartoon style with thick black outlines and soft pastel colors. "
    "Simple and cute design: big round head, small dot eyes, and a mouth drawn with a single curved line (a small upward arc). "
    "soft pastel colors, simple and cute, similar to hand-drawn ink and flat coloring."
)

# 重新啟動編號
style_prefix = (
    "In the style of Snoopy, Peanuts comic strip, minimalist line art, big round head, small dot eyes, thick outlines. "
)

style_prefix = (
    "Style of Snoopy, Peanuts comic strip."
)

style_prefix = (
    "A cartoon character in the style of peanuts comic."
)

style_prefix = (
    "A cartoon version of the following person in Peanuts comic strip style (like Snoopy, minimalist line art, big round head, small dot eyes, thick outlines): "
)
'''
style_prefix = (
    "A cartoon version of the following person in Peanuts comic strip style (like Snoopy, coloful, minimalist line art, big round head, small dot eyes, thick outlines): "
)


# 建立新字典：key 一樣，value 是加入風格後的新 prompt
new_data = {}
for filename, description in data.items():
    full_prompt = style_prefix + description
    new_data[filename] = full_prompt

# 輸出成新的 JSON 檔案
with open("/nfs/nas-6.1/leecc/aiHW1/Phi4_CeleFaces100_3_2_snoopy_5.json", "w") as f:
    json.dump(new_data, f, indent=2)

print("已成功產生含 prompt 的 JSON 檔案 output_prompts.json")
