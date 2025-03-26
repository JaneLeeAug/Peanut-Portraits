# Peanut-Portraits

A two-stage pipeline for generating stylized portraits using image captioning and generative models. This project includes both text-to-image and image-to-image functionalities, supporting custom style prompts.

---

## 📌 Project Structure

This project is divided into two main parts:

---

## 🖼️ Part 1: Image Captioning

Generate captions for the CeleFaces100 dataset using BLIP or Phi models.

### Available Scripts

- `BLIP_flickr.py`
- `BLIP_MS.py`
- `phi_Flickr30k.py`
- `phi_MS.py`

### Instructions

1. **Set the `output_path`** in any of the above scripts according to your desired output location.
2. *(Optional)* Modify the prompt inside the script to suit your needs.
3. Run the script to obtain a JSON file containing image captions.

---

## 🎨 Part 2: Stylized Image Generation

### 🔹 Option 1: Text-to-Image

Generate images from styled captions.

#### Steps

1. Run `phi_100.py` to generate captions for the CeleFaces100 dataset.
2. Run `snoopy_prompting.py` to add style prefixes to the caption JSON.  
   - There are multiple style prefix options available inside the script.
3. Run `stable_text_full.py` to generate images using the styled captions.  
   - **Make sure to set `input_file` and `output_file` correctly.**

---

### 🔸 Option 2: Image-to-Image

Generate stylized versions of existing images using the style-enhanced captions.

#### Steps

1. Run `phi_100.py` to generate captions for the CeleFaces100 dataset.
2. Run `snoopy_prompting.py` to add style prefixes to the caption JSON.  
   - Explore different style prefixes available in the script.
3. Run `stable_image_text.py` to generate the stylized images.  
   - **Ensure `input_file` and `output_file` are correctly configured.**

---

## 🛠️ Requirements

- Python >= 3.8  
- PyTorch  
- Transformers (HuggingFace)  
- Diffusers  
- Other dependencies listed in `requirements.txt`

Install with:

```bash
pip install -r requirements.txt
