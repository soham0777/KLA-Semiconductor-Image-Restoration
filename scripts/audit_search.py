import os
import re

TERMS = ["Sobolev", "19.1", r"C:\Users\kadus", "KLA-Hackathon-2026"]
EXCLUDE_DIRS = {".git", "__pycache__", "template_images", "final_pdf_slides"}
EXCLUDE_EXTS = {".npy", ".npz", ".png", ".jpg", ".pdf", ".pptx", ".pyc"}

def run_search():
    root_dir = os.getcwd()
    matches = []
    
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in EXCLUDE_EXTS:
                continue
            fpath = os.path.join(root, f)
            relpath = os.path.relpath(fpath, root_dir)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as file_obj:
                    for line_num, line in enumerate(file_obj, 1):
                        for term in TERMS:
                            if term.lower() in line.lower():
                                matches.append((term, relpath, line_num, line.strip()))
            except Exception as e:
                pass
                
    print(f"=== SEARCH RESULTS BEFORE CORRECTION ({len(matches)} matches found) ===")
    for term, relpath, line_num, line in matches:
        safe_line = line.encode('ascii', errors='replace').decode('ascii')
        print(f"[{term}] {relpath}:{line_num} -> {safe_line[:120]}")
    return matches

if __name__ == "__main__":
    run_search()
