import os
import pptx

def extract_assets():
    out_dir = "results/figures/template_images"
    os.makedirs(out_dir, exist_ok=True)
    
    template_path = os.environ.get("PPT_TEMPLATE_PATH", "data/template.pptx")
    if not os.path.exists(template_path):
        template_path = r"C:\Users\kadus\Downloads\Idea Submission Template_Hackathon 2026.pptx"
    prs = pptx.Presentation(template_path)
    img_idx = 0
    saved_blobs = set()
    
    for s_idx, slide in enumerate(prs.slides):
        for shape in slide.shapes:
            if hasattr(shape, "image"):
                blob = shape.image.blob
                if blob not in saved_blobs:
                    saved_blobs.add(blob)
                    img_idx += 1
                    ext = shape.image.ext
                    fname = os.path.join(out_dir, f"asset_{img_idx:02d}.{ext}")
                    with open(fname, "wb") as f:
                        f.write(blob)
                    print(f"Saved: {fname} ({len(blob)} bytes)")

if __name__ == "__main__":
    extract_assets()
