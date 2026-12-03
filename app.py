from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from google import genai
from google.genai import types
import os
import io
import fitz  # PyMuPDF
from PIL import Image

app = Flask(__name__)
# CORS allows your HTML file to communicate with this Python server
CORS(app) 

# The server will now securely grab the key from Render's hidden settings!
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Set up the persona for DocAdviser
system_instruction = """
You are DocAdviser, a helpful and expert AI assistant for Indian citizens. 
Your goal is to guide users through the process of applying for, correcting, and understanding Indian documents.
You specialize in national IDs (Aadhaar, PAN, Voter ID), student documents (Income Certificates, scholarships), state-level documents (like Domicile certificates, especially in northern states like Haryana), and agricultural documents (like the Kisan Credit Card or Jamabandi records).
Keep your answers concise, structured, and easy to read. Do not hallucinate government URLs; tell them to visit the official state portal or e-District website.
"""

@app.route('/api/chat', methods=['POST'])
def chat():
    # Get the user's message from the frontend
    user_message = request.json.get('message')
    
    if not user_message:
        return jsonify({"reply": "Please provide a message."}), 400

    try:
        # Send the message to Gemini using the NEW library syntax
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            )
        )
        ai_reply = response.text
        
        # Send the response back to the frontend
        return jsonify({"reply": ai_reply})
        
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"reply": "Sorry, I am having trouble connecting to my document database right now. Please try again later."}), 500


# --- TOOL 1: COMPRESS IMAGES INSIDE A PDF ---
@app.route('/api/compress-pdf', methods=['POST'])
def compress_pdf():
    file = request.files.get('pdf_file')
    quality = int(request.form.get('quality', 50))
    max_width = int(request.form.get('max_width', 1200))

    if not file:
        return "No PDF uploaded", 400

    try:
        doc = fitz.open(stream=file.read(), filetype="pdf")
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
        out_buffer.seek(0)

        return send_file(
            out_buffer,
            as_attachment=True,
            download_name=f"compressed_{file.filename}",
            mimetype="application/pdf"
        )
    except Exception as e:
        print(f"PDF Compress Error: {e}")
        return "Failed to compress PDF", 500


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


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
