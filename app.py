from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from google import genai
from google.genai import types
import os
import io
import fitz  # PyMuPDF
from PIL import Image, ImageOps

app = Flask(__name__)
CORS(app)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

system_instruction = """
You are DocAdviser, a helpful and expert AI assistant for Indian citizens. 
Your goal is to guide users through the process of applying for, correcting, and understanding Indian documents.
You specialize in national IDs (Aadhaar, PAN, Voter ID), student documents (Income Certificates, scholarships), state-level documents (like Domicile certificates, especially in northern states like Haryana), and agricultural documents (like the Kisan Credit Card or Jamabandi records).
Keep your answers concise, structured, and easy to read. Do not hallucinate government URLs; tell them to visit the official state portal or e-District website.
"""

@app.route('/api/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({"reply": "Please provide a message."}), 400

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            )
        )
        return jsonify({"reply": response.text})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"reply": "Sorry, I am having trouble connecting to my document database right now. Please try again later."}), 500


# --- TOOL 1: COMPRESS IMAGE OR PDF TO EXACT TARGET KB ---
@app.route('/api/compress-target', methods=['POST'])
def compress_target():
    file = request.files.get('file')
    target_kb = int(request.form.get('target_kb', 50))
    target_bytes = max(5, target_kb) * 1024

    if not file:
        return "No file uploaded", 400

    filename = file.filename.lower()

    try:
        # Case A: File is a PDF
        if filename.endswith('.pdf'):
            raw_pdf = file.read()
            quality = 75
            max_width = 1200
            out_buffer = io.BytesIO()

            for _ in range(8):
                doc = fitz.open(stream=raw_pdf, filetype="pdf")
                processed_xrefs = set()

                for page in doc:
                    for img in page.get_images(full=True):
                        xref = img[0]
                        if xref in processed_xrefs:
                            continue
                        processed_xrefs.add(xref)

                        base_image = doc.extract_image(xref)
                        pil_img = Image.open(io.BytesIO(base_image["image"]))

                        if pil_img.mode in ("RGBA", "P"):
                            pil_img = pil_img.convert("RGB")

                        if pil_img.width > max_width:
                            ratio = max_width / float(pil_img.width)
                            new_height = int(float(pil_img.height) * ratio)
                            pil_img = pil_img.resize((max_width, new_height), Image.Resampling.LANCZOS)

                        img_buffer = io.BytesIO()
                        pil_img.save(img_buffer, format="JPEG", quality=quality, optimize=True)
                        page.replace_image(xref, stream=img_buffer.getvalue())

                out_buffer = io.BytesIO()
                doc.save(out_buffer, garbage=4, deflate=True)
                doc.close()

                if out_buffer.tell() <= target_bytes:
                    break

                if quality > 20:
                    quality -= 15
                else:
                    max_width = int(max_width * 0.75)

            out_buffer.seek(0)
            return send_file(
                out_buffer,
                as_attachment=True,
                download_name=f"compressed_{target_kb}kb_{file.filename}",
                mimetype="application/pdf"
            )

        # Case B: File is an Image (JPG, PNG, WEBP, etc.)
        else:
            pil_img = Image.open(file.stream)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")

            quality = 90
            out_buffer = io.BytesIO()

            for _ in range(12):
                out_buffer = io.BytesIO()
                pil_img.save(out_buffer, format="JPEG", quality=quality, optimize=True)

                if out_buffer.tell() <= target_bytes:
                    break

                if quality > 15:
                    quality -= 10
                else:
                    # Downscale dimensions if lowest quality still exceeds target KB
                    new_w = max(50, int(pil_img.width * 0.8))
                    new_h = max(50, int(pil_img.height * 0.8))
                    pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            out_buffer.seek(0)
            base_name = os.path.splitext(file.filename)[0]
            return send_file(
                out_buffer,
                as_attachment=True,
                download_name=f"{base_name}_{target_kb}kb.jpg",
                mimetype="image/jpeg"
            )

    except Exception as e:
        print(f"Compress Target Error: {e}")
        return "Failed to compress file", 500


# --- TOOL 2: MULTIPLE IMAGES TO SINGLE PDF ---
@app.route('/api/images-to-pdf', methods=['POST'])
def images_to_pdf():
    files = request.files.getlist('image_files')
    quality = int(request.form.get('quality', 80))

    if not files or files[0].filename == "":
        return "No images uploaded", 400

    try:
        rgb_images = []
        for f in files:
            img = Image.open(f.stream)
            if img.mode != "RGB":
                img = img.convert("RGB")
            rgb_images.append(img)

        out_buffer = io.BytesIO()
        rgb_images[0].save(
            out_buffer,
            format="PDF",
            save_all=True,
            append_images=rgb_images[1:],
            quality=quality,
            optimize=True
        )
        out_buffer.seek(0)

        return send_file(
            out_buffer,
            as_attachment=True,
            download_name="combined_images.pdf",
            mimetype="application/pdf"
        )
    except Exception as e:
        print(f"Images to PDF Error: {e}")
        return "Failed to convert images to PDF", 500


# --- TOOL 3: CROP / RESIZE IMAGE TO EXACT WIDTH x HEIGHT ---
@app.route('/api/crop-resize', methods=['POST'])
def crop_resize():
    file = request.files.get('image_file')
    width = int(request.form.get('width', 200))
    height = int(request.form.get('height', 230))

    if not file:
        return "No image uploaded", 400

    if width < 10 or height < 10 or width > 5000 or height > 5000:
        return "Width and height must be between 10 and 5000 pixels", 400

    try:
        pil_img = Image.open(file.stream)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        # Smart center-crop + resize to exact pixel dimensions without distortion
        cropped_img = ImageOps.fit(pil_img, (width, height), method=Image.Resampling.LANCZOS)

        out_buffer = io.BytesIO()
        cropped_img.save(out_buffer, format="JPEG", quality=92, optimize=True)
        out_buffer.seek(0)

        base_name = os.path.splitext(file.filename)[0]
        return send_file(
            out_buffer,
            as_attachment=True,
            download_name=f"{base_name}_{width}x{height}.jpg",
            mimetype="image/jpeg"
        )
    except Exception as e:
        print(f"Crop Resize Error: {e}")
        return "Failed to crop/resize image", 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
