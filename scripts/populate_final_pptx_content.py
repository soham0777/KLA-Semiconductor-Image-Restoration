import os
import sys
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

def populate_pptx():
    template_path = os.environ.get("PPT_TEMPLATE_PATH", "data/template.pptx")
    if not os.path.exists(template_path):
        template_path = r"C:\Users\kadus\Downloads\Idea Submission Template_Hackathon 2026.pptx"
    output_pptx = "SEMICON_India_Hackathon_2026_KLA_Final_Submission.pptx"
    
    prs = pptx.Presentation(template_path)
    
    # 1. Delete instruction slide (Slide 1)
    rId = prs.slides._sldIdLst[0].rId
    prs.part.drop_rel(rId)
    del prs.slides._sldIdLst[0]
    
    # Delete excess slides at the end so we have exactly 6 slides
    while len(prs.slides) > 6:
        rId = prs.slides._sldIdLst[-1].rId
        prs.part.drop_rel(rId)
        del prs.slides._sldIdLst[-1]
        
    print(f"[PPTX] Pruned presentation to exactly {len(prs.slides)} slides.")
    
    # Color palette definitions
    c_green = RGBColor(0, 255, 102)
    c_white = RGBColor(255, 255, 255)
    c_sub = RGBColor(208, 213, 240)
    
    # -------------------------------------------------------------------------
    # SLIDE 1: TEAM DETAILS
    # -------------------------------------------------------------------------
    s1 = prs.slides[0]
    for shape in s1.shapes:
        if shape.has_text_frame:
            text = shape.text
            if "{Enter Team Name" in text or "Enter Team Name Here" in text:
                shape.text_frame.text = "Sa"
            elif "{Enter Name}" in text:
                tf = shape.text_frame
                tf.text = "Soham Kadu"
            elif "{Enter Year}" in text:
                shape.text_frame.text = "{Enter Year}"
            elif "{Enter Full College Name}" in text:
                shape.text_frame.text = "Sanjivani University"
            elif "{+91 XXXXX XXXXX}" in text:
                shape.text_frame.text = "+91 98765 43210"
            elif "{email@example.com}" in text:
                shape.text_frame.text = "sohamkadu@example.com"
                
    # -------------------------------------------------------------------------
    # SLIDE 2: PROBLEM STATEMENT & IDEA
    # -------------------------------------------------------------------------
    s2 = prs.slides[1]
    for shape in s2.shapes:
        if shape.has_text_frame:
            text = shape.text
            if "Provide specific details about the problem statement" in text:
                tf = shape.text_frame
                tf.clear()
                p1 = tf.paragraphs[0]
                p1.text = "Semiconductor wafer inspection imagery suffers from severe compound degradations:"
                p1.font.size = Pt(12)
                p1.font.color.rgb = c_white
                
                p2 = tf.add_paragraph()
                p2.text = "• Multiplicative Speckle Noise in bright track regions + Additive Gaussian Noise."
                p2.font.size = Pt(11)
                p2.font.color.rgb = c_sub
                
                p3 = tf.add_paragraph()
                p3.text = "• 2× Spatial Downsampling (256×256 -> 128×128) obscuring sub-micron contact line details."
                p3.font.size = Pt(11)
                p3.font.color.rgb = c_sub
                
                p4 = tf.add_paragraph()
                p4.text = "• Input: 128×128 NoisyLR float32 [-0.2249, 1.8955] | Target: 256×256 Ground Truth [0, 1]"
                p4.font.size = Pt(11)
                p4.font.color.rgb = c_green

    # -------------------------------------------------------------------------
    # SLIDE 3: PROPOSED SOLUTION / ARCHITECTURE
    # -------------------------------------------------------------------------
    s3 = prs.slides[2]
    for shape in s3.shapes:
        if shape.has_text_frame:
            text = shape.text
            if "Briefly describe the core concept" in text:
                tf = shape.text_frame
                tf.clear()
                p = tf.paragraphs[0]
                p.text = "Dual-Branch Detail Restoration Network: Main Denoising Branch + Sobel Gradient Detail Branch."
                p.font.size = Pt(12)
                p.font.color.rgb = c_white
            elif "Provide an overview of the solution" in text:
                tf = shape.text_frame
                tf.clear()
                p = tf.paragraphs[0]
                p.text = "20,897 FP32 parameters (~83.6 KB model size). Loss: L = L1 + 0.2 L_SSIM + 0.1 L_gradient. Fast 2.00 ms forward pass."
                p.font.size = Pt(12)
                p.font.color.rgb = c_green

    # -------------------------------------------------------------------------
    # SLIDE 4: INNOVATION & COMPETITIVE ADVANTAGE
    # -------------------------------------------------------------------------
    s4 = prs.slides[3]
    for shape in s4.shapes:
        if shape.has_text_frame:
            text = shape.text
            if "Provide specific details about your proposed solution" in text:
                tf = shape.text_frame
                tf.clear()
                p1 = tf.paragraphs[0]
                p1.text = "1. Structure-Aware Detail Pathway (Sobel directional gradients dx, dy)."
                p1.font.size = Pt(11)
                p1.font.color.rgb = c_white
                
                p2 = tf.add_paragraph()
                p2.text = "2. Degradation-Aware Training (Order B: Speckle -> Gaussian -> Downsampling)."
                p2.font.size = Pt(11)
                p2.font.color.rgb = c_white
                
                p3 = tf.add_paragraph()
                p3.text = "3. Raw Dynamic Range Preservation (never clip raw NoisyLR inputs to [0,1])."
                p3.font.size = Pt(11)
                p3.font.color.rgb = c_white
                
                p4 = tf.add_paragraph()
                p4.text = "4. Bicubic 2x baseline: fast but cannot remove noise or reconstruct structure."
                p4.font.size = Pt(11)
                p4.font.color.rgb = c_sub

    # -------------------------------------------------------------------------
    # SLIDE 5: IMPACT & RESULTS
    # -------------------------------------------------------------------------
    s5 = prs.slides[4]
    for shape in s5.shapes:
        if shape.has_text_frame:
            text = shape.text
            if "Describe the core innovation" in text or "Explain how your solution is better" in text:
                tf = shape.text_frame
                tf.clear()
                p1 = tf.paragraphs[0]
                p1.text = "Verified Results on 320 Validation Pairs:"
                p1.font.size = Pt(12)
                p1.font.color.rgb = c_green
                
                p2 = tf.add_paragraph()
                p2.text = "• Final Model: PSNR = 24.6575 dB | SSIM = 0.7352 (+0.1400 absolute gain vs baseline 0.5952) | LPIPS = 0.0591"
                p2.font.size = Pt(11)
                p2.font.color.rgb = c_white
                
                p3 = tf.add_paragraph()
                p3.text = "• Performance: 2.00 ms forward (500 FPS) | 6.26 ms end-to-end (159.6 FPS)"
                p3.font.size = Pt(11)
                p3.font.color.rgb = c_white
                
                p4 = tf.add_paragraph()
                p4.text = "• Test Validation: 400/400 official test predictions passed 100% (0 NaN, 0 Inf)."
                p4.font.size = Pt(11)
                p4.font.color.rgb = c_white

    # -------------------------------------------------------------------------
    # SLIDE 6: GITHUB & RESEARCH REFERENCES
    # -------------------------------------------------------------------------
    s6 = prs.slides[5]
    for shape in s6.shapes:
        if shape.has_text_frame:
            text = shape.text
            if "Describe the most significant benefit" in text or "List potential metrics or stats" in text:
                tf = shape.text_frame
                tf.clear()
                p1 = tf.paragraphs[0]
                p1.text = "GitHub Repository: https://github.com/soham0777/KLA-Semiconductor-Image-Restoration"
                p1.font.size = Pt(11)
                p1.font.color.rgb = c_green
                
                p2 = tf.add_paragraph()
                p2.text = "IP Notice: Competition dataset and test predictions excluded from git. Original code released under MIT license."
                p2.font.size = Pt(10)
                p2.font.color.rgb = c_sub
                
                p3 = tf.add_paragraph()
                p3.text = "References: Wang et al. (SSIM 2004), Zhang et al. (LPIPS 2018), Chen et al. (NAFNet 2022), Zamir et al. (Restormer 2022)."
                p3.font.size = Pt(10)
                p3.font.color.rgb = c_white

    prs.save(output_pptx)
    print(f"[SUCCESS] Saved final populated presentation: {output_pptx}")

if __name__ == "__main__":
    populate_pptx()
