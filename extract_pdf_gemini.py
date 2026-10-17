"""Extract text from Nepali PDFs to .txt files using Gemini OCR."""
import os
import sys
import time
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Gemini
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("Error: GEMINI_API_KEY environment variable not found.", file=sys.stderr)
    print("Please set your API key in a .env file or environment variable.", file=sys.stderr)
    sys.exit(1)

genai.configure(api_key=api_key)

# Skip English PDF
SKIP = {"civil_code_1st_amendment_en.pdf"}

def extract_pdf_with_gemini(pdf_path: str, out_path: str) -> dict:
    """Uploads a PDF to Gemini and extracts its text."""
    try:
        # Upload the file to Gemini
        print(f"Uploading {pdf_path} to Gemini...")
        uploaded_file = genai.upload_file(path=pdf_path)
        
        # Wait for file processing to complete if necessary
        while uploaded_file.state.name == "PROCESSING":
            print("File is processing, waiting 5 seconds...")
            time.sleep(5)
            uploaded_file = genai.get_file(uploaded_file.name)
            
        if uploaded_file.state.name == "FAILED":
            raise Exception("File processing failed in Gemini.")
        
        print("File uploaded successfully. Starting text extraction...")
        
        # We use gemini-1.5-pro for best OCR quality, especially with Nepali text
        model = genai.GenerativeModel(model_name="gemini-1.5-pro")
        
        prompt = (
            "You are an expert OCR system. Please transcribe the exact text from this "
            "document. The document is primarily in Nepali. Extract everything exactly "
            "as it is, maintaining paragraphs, structure, and order. Do NOT summarize. "
            "Do NOT add any of your own commentary. Output only the extracted Nepali text."
        )
        
        response = model.generate_content([uploaded_file, prompt])
        
        full_text = response.text
        
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(full_text)
            
        # Clean up the file from Gemini storage
        genai.delete_file(uploaded_file.name)
        
        total_chars = len(full_text.strip())
        return {
            "chars": total_chars,
            "success": True,
            "error": None
        }
        
    except Exception as e:
        return {
            "chars": 0,
            "success": False,
            "error": str(e)
        }

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base)
    
    # Process files from pdf_files/ directory directly
    pdf_dir = "pdf_files"
    if not os.path.isdir(pdf_dir):
        print(f"Directory {pdf_dir} not found.", file=sys.stderr)
        sys.exit(1)
        
    out_dir = "txt_files"
    os.makedirs(out_dir, exist_ok=True)
    
    pdfs = sorted(f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf") and f not in SKIP)
    if not pdfs:
        print("No PDF files found.", file=sys.stderr)
        sys.exit(1)

    log_lines = []
    
    for i, pdf in enumerate(pdfs):
        pdf_path = os.path.join(pdf_dir, pdf)
        stem = os.path.splitext(pdf)[0]
        out_path = os.path.join(out_dir, f"{stem}.txt")
        
        print(f"\nProcessing {i+1}/{len(pdfs)}: {pdf}")
        info = extract_pdf_with_gemini(pdf_path, out_path)
        
        if info["success"]:
            log_lines.append(f"{pdf} -> {stem}.txt | chars={info['chars']} | SUCCESS")
            print(f"Success! Extracted {info['chars']} characters.")
        else:
            log_lines.append(f"{pdf} -> {stem}.txt | ERROR: {info['error']}")
            print(f"Error: {info['error']}")
            
        # Add a sleep delay to respect API rate limits
        if i < len(pdfs) - 1:
            print("Waiting 15 seconds to avoid rate limits...")
            time.sleep(15)

    log_path = os.path.join(base, "extraction_gemini_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print("\n--- Extraction Summary ---")
    print("\n".join(log_lines))
    print(f"\nLog saved to {log_path}")

if __name__ == "__main__":
    main()
