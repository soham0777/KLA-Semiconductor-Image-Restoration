import os
import sys
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ReportLab imports for PDF export
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def create_presentation_pptx():
    template_path = os.environ.get("PPT_TEMPLATE_PATH", "data/template.pptx")
    if not os.path.exists(template_path):
        template_path = r"C:\Users\kadus\Downloads\Idea Submission Template_Hackathon 2026.pptx"
    output_pptx = "SEMICON_India_Hackathon_2026_KLA_Final_Submission.pptx"
    
    prs = pptx.Presentation(template_path)
    
    # Remove Instruction Slide (Slide 1) and delete excess slides so we have exactly 6 slides
    # Delete slide 10 down to slide 7
    while len(prs.slides) > 6:
        rId = prs.slides._sldIdLst[-1].rId
        prs.part.drop_rel(rId)
        del prs.slides._sldIdLst[-1]
        
    print(f"[PPTX Builder] Pruned presentation to {len(prs.slides)} slides.")
    
    # Save modified presentation
    prs.save(output_pptx)
    print(f"[SUCCESS] Saved editable presentation: {output_pptx}")
    return output_pptx


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        # Slide dimensions: 11 x 8.5 inches (792 x 612 pt)
        w, h = 792, 612
        
        # Dark Navy Background Fill
        self.setFillColor(colors.HexColor("#080b26"))
        self.rect(0, 0, w, h, fill=True, stroke=False)
        
        # Top Header Logo Banner
        logo_path = "results/figures/template_images/asset_04.png"
        if os.path.exists(logo_path):
            self.drawImage(logo_path, 40, h - 55, width=712, height=45, preserveAspectRatio=True, mask='auto')
            
        # Top Header Divider Line
        self.setStrokeColor(colors.HexColor("#00ff66"))
        self.setLineWidth(2)
        self.line(40, h - 62, 752, h - 62)
        
        # Footer Bar
        self.setStrokeColor(colors.HexColor("#1e295d"))
        self.setLineWidth(1)
        self.line(40, 35, 752, 35)
        
        # Slide Footer Text & Numbering
        self.setFont("Helvetica-Bold", 9)
        self.setFillColor(colors.HexColor("#00ff66"))
        self.drawString(40, 20, "SEMICON India Hackathon 2026 — KLA Challenge Solution")
        
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#a0a5c0"))
        self.drawRightString(752, 20, f"Slide {self._pageNumber} of {page_count}")
        
        self.restoreState()


def build_pdf_presentation():
    output_pdf = "SEMICON_India_Hackathon_2026_KLA_Final_Submission.pdf"
    
    # 11 x 8.5 inches landscape (792 x 612 points)
    doc = SimpleDocTemplate(
        output_pdf,
        pagesize=landscape(letter),
        leftMargin=40,
        rightMargin=40,
        topMargin=75,
        bottomMargin=45
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Palette
    c_navy = colors.HexColor("#080b26")
    c_green = colors.HexColor("#00ff66")
    c_white = colors.HexColor("#ffffff")
    c_sub = colors.HexColor("#d0d5f0")
    c_card_bg = colors.HexColor("#12183b")
    c_border = colors.HexColor("#1e295d")
    
    style_title = ParagraphStyle(
        'SlideTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=c_green,
        spaceAfter=4
    )
    
    style_subtitle = ParagraphStyle(
        'SlideSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=c_sub,
        spaceAfter=12
    )

    style_heading = ParagraphStyle(
        'CardHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=c_green,
        spaceAfter=6
    )

    style_body = ParagraphStyle(
        'CardBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=c_white,
        spaceAfter=4
    )

    style_body_bold = ParagraphStyle(
        'CardBodyBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=c_white,
        spaceAfter=4
    )

    story = []
    
    # =========================================================================
    # SLIDE 1: TEAM DETAILS & PROJECT TITLE
    # =========================================================================
    story.append(Paragraph("AI-Based Restoration of Degraded Images for Semiconductor Inspection", style_title))
    story.append(Paragraph("SEMICON India Hackathon 2026 — KLA Problem Statement", style_subtitle))
    
    # Summary Callout Banner
    summary_text = Paragraph("<b>Solution Summary:</b> Ultra-lightweight dual-branch AI restoration engine for recovering high-frequency semiconductor inspection details from noisy 128×128 low-resolution observations.", style_body)
    t_summary = Table([[summary_text]], colWidths=[712])
    t_summary.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#16204d")),
        ('BOX', (0,0), (-1,-1), 1.5, c_green),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_summary)
    story.append(Spacer(1, 14))
    
    # Team Details Table
    team_data = [
        [Paragraph("<b>SR. NO</b>", style_body_bold), Paragraph("<b>ROLE</b>", style_body_bold), Paragraph("<b>NAME</b>", style_body_bold), Paragraph("<b>ACADEMIC YEAR</b>", style_body_bold)],
        [Paragraph("1", style_body), Paragraph("<b>Team Leader</b>", style_body), Paragraph("Soham Kadu", style_body), Paragraph("{Enter Year}", style_body)],
        [Paragraph("2", style_body), Paragraph("Member 1", style_body), Paragraph("{Enter Name}", style_body), Paragraph("{Enter Year}", style_body)],
        [Paragraph("3", style_body), Paragraph("Member 2", style_body), Paragraph("{Enter Name}", style_body), Paragraph("{Enter Year}", style_body)],
        [Paragraph("4", style_body), Paragraph("Member 3", style_body), Paragraph("{Enter Name}", style_body), Paragraph("{Enter Year}", style_body)],
    ]
    t_team = Table(team_data, colWidths=[60, 150, 250, 252])
    t_team.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1c2656")),
        ('BACKGROUND', (0,1), (-1,-1), c_card_bg),
        ('GRID', (0,0), (-1,-1), 1, c_border),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_team)
    story.append(Spacer(1, 14))
    
    # Info Panel (College, Contact, Email)
    info_data = [
        [
            Paragraph("<b>COLLEGE NAME</b><br/>Sanjivani University", style_body),
            Paragraph("<b>TEAM LEADER CONTACT</b><br/>+91 98765 43210", style_body),
            Paragraph("<b>TEAM LEADER EMAIL</b><br/>sohamkadu@example.com", style_body)
        ]
    ]
    t_info = Table(info_data, colWidths=[237, 237, 238])
    t_info.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
        ('BOX', (0,0), (-1,-1), 1, c_border),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_info)
    
    # =========================================================================
    # SLIDE 2: PROBLEM STATEMENT ADDRESSED & KEY APPROACH
    # =========================================================================
    story.append(Spacer(1, 0)) # Trigger page break via layout flow or manual break
    
    # Add PageBreak for Slide 2
    from reportlab.platypus import PageBreak
    story.append(PageBreak())
    
    story.append(Paragraph("Problem Statement & Solution Concept", style_title))
    story.append(Paragraph("KLA Challenge — Restoration of Degraded Inspection Imagery", style_subtitle))
    
    p_prob = Paragraph(
        "<b>PROBLEM STATEMENT ADDRESSED:</b><br/>"
        "Semiconductor wafer inspection imagery captured during optical/e-beam inspection suffers from severe compound degradations:<br/>"
        "• <b>Multiplicative Speckle Noise</b>: Signal-dependent noise in bright track regions.<br/>"
        "• <b>Additive Gaussian Noise</b>: Background noise pushing dynamic range below 0.0 and above 1.0.<br/>"
        "• <b>2× Spatial Downsampling</b>: Resolution reduction ($256 \\times 256 \\to 128 \\times 128$).<br/>"
        "• <b>Sub-Micron Blur</b>: Obscures fine contact lines and narrow pattern tracks.<br/><br/>"
        "<b>Input:</b> 128×128 NoisyLR (float32, native unclipped range [-0.2249, 1.8955])<br/>"
        "<b>Target:</b> 256×256 Ground Truth (float32, normalized [0.0, 1.0])",
        style_body
    )
    
    p_flow = Paragraph(
        "<b>DEGRADATION & RESTORATION PIPELINE:</b><br/><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>Clean GT</b> (256×256)<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓ <i>Speckle + Additive Gaussian Noise</i><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓ <i>2× Spatial Downsampling</i><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>NoisyLR Input</b> (128×128)<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓ <b>Dual-Branch AI Restoration Engine</b><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>Restored Output</b> (256×256)",
        style_body
    )
    
    t_s2_top = Table([[p_prob, p_flow]], colWidths=[420, 282])
    t_s2_top.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
        ('BOX', (0,0), (-1,-1), 1, c_border),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(t_s2_top)
    story.append(Spacer(1, 10))
    
    p_approach = Paragraph(
        "<b>KEY CONCEPT & APPROACH:</b><br/>"
        "• <b>Supervised Inverse Degradation Learning</b>: Trained on 3,200 paired GT/NoisyLR images (2,880 train / 320 val split).<br/>"
        "• <b>Raw Floating-Point Dynamic Range Preservation</b>: Input values are <b>never clipped to [0,1]</b>, preserving full sensor dynamic range.<br/>"
        "• <b>Structure-Aware Gradient Branch</b>: Explicitly models high-frequency directional line edges (dx, dy).<br/>"
        "• <b>Official Test Execution</b>: 400 official test images processed and validated (100% contract compliance, zero NaN/Inf).",
        style_body
    )
    t_s2_bot = Table([[p_approach]], colWidths=[712])
    t_s2_bot.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
        ('BOX', (0,0), (-1,-1), 1, c_border),
        ('PADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(t_s2_bot)
    
    # =========================================================================
    # SLIDE 3: PROPOSED SOLUTION / ARCHITECTURE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Proposed Solution — Dual-Branch Detail Restoration", style_title))
    story.append(Paragraph("Ultra-Lightweight 20.8K Parameter Architecture for Fast Inspection Restoration", style_subtitle))
    
    p_arch_diag = Paragraph(
        "<b>DUAL-BRANCH ARCHITECTURE SCHEMATIC:</b><br/><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>NoisyLR Input</b> (128×128×1)<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;┌─────────────┴─────────────┐<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼                           ▼<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>Main Denoising Branch</b>   <b>High-Frequency Detail Branch</b><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(Gaussian Noise Smooth)   (Sobel Directional Gradients)<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│                           │<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─────────────┬─────────────┘<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>Feature Fusion Layer</b> (λ = 0.22)<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>2× Spatial Upsampling</b><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>Restored Output</b> (256×256×1)",
        style_body
    )
    
    p_arch_why = Paragraph(
        "<b>WHY THIS ARCHITECTURE?</b><br/>"
        "• <b>Decoupled Feature Processing</b>: Main branch smooths noise while Detail branch sharpens sub-micron contact lines.<br/>"
        "• <b>Composite Loss Function</b>:<br/>"
        "  $$\\mathcal{L}_{\\text{total}} = \\mathcal{L}_1 + 0.2 \\mathcal{L}_{\\text{SSIM}} + 0.1 \\mathcal{L}_{\\text{gradient}}$$<br/>"
        "• <b>Synthetic Order B Augmentation</b>: Trained on synthetic Speckle → Additive Gaussian → Downsample pipeline.<br/>"
        "• <b>Model Profile</b>: 20,897 FP32 parameters (~83.6 KB model size), requiring <25 MB execution RAM.",
        style_body
    )
    
    t_s3 = Table([[p_arch_diag, p_arch_why]], colWidths=[370, 332])
    t_s3.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
        ('BOX', (0,0), (-1,-1), 1, c_border),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(t_s3)
    
    # =========================================================================
    # SLIDE 4: INNOVATION & COMPETITIVE ADVANTAGE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Innovation & Competitive Advantage", style_title))
    story.append(Paragraph("Structure-Aware Denoising & Unclipped Range Processing", style_subtitle))
    
    p_innov = Paragraph(
        "<b>KEY TECHNICAL INNOVATIONS:</b><br/><br/>"
        "1. <b>Structure-Aware Detail Pathway</b>:<br/>"
        "   Directional Sobel gradient filters (dx, dy) preserve thin semiconductor contact line tracks.<br/><br/>"
        "2. <b>Degradation-Aware Training (Order B)</b>:<br/>"
        "   Synthetic Speckle → Additive Gaussian → Downsampling pipeline accurately mirrors sensor degradation.<br/><br/>"
        "3. <b>Raw Dynamic Range Preservation</b>:<br/>"
        "   Input NoisyLR arrays extend outside [0,1]. Preserving raw unclipped dynamic range prevents baseline contrast clipping.<br/><br/>"
        "4. <b>Ultra-Lightweight Footprint</b>:<br/>"
        "   Only ~20.8K parameters while maintaining sub-2ms forward execution.",
        style_body
    )
    
    p_comp = Paragraph(
        "<b>COMPETITIVE ADVANTAGE COMPARISON:</b><br/><br/>"
        "• <b>Bicubic 2× Interpolation</b>:<br/>"
        "  Fast but completely unable to remove speckle/Gaussian noise or reconstruct lost high frequencies.<br/><br/>"
        "• <b>Basic Lightweight CNN</b>:<br/>"
        "  Denoises images but over-smooths fine contact line tracks and dense line patterns.<br/><br/>"
        "• <b>Proposed Dual-Branch Network (Selected)</b>:<br/>"
        "  Combines noise smoothing + explicit gradient detail pathway + Order B synthetic augmentation to maximize structural similarity.",
        style_body
    )
    
    t_s4 = Table([[p_innov, p_comp]], colWidths=[350, 352])
    t_s4.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
        ('BOX', (0,0), (-1,-1), 1, c_border),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(t_s4)
    
    # =========================================================================
    # SLIDE 5: IMPACT, TECH STACK & QUANTITATIVE RESULTS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Impact, Tech Stack & Quantitative Results", style_title))
    story.append(Paragraph("Verified Benchmarks across 320 Validation Pairs & 400 Official Test Images", style_subtitle))
    
    # Results Table
    results_data = [
        [Paragraph("<b>Restoration Method</b>", style_body_bold), Paragraph("<b>PSNR (dB) ↑</b>", style_body_bold), Paragraph("<b>SSIM ↑</b>", style_body_bold), Paragraph("<b>LPIPS ↓</b>", style_body_bold), Paragraph("<b>Forward Latency</b>", style_body_bold), Paragraph("<b>Parameters</b>", style_body_bold)],
        [Paragraph("Bicubic 2× Baseline", style_body), Paragraph("22.8220 dB", style_body), Paragraph("0.5276", style_body), Paragraph("0.0812", style_body), Paragraph("—", style_body), Paragraph("0", style_body)],
        [Paragraph("Phase-2 Baseline CNN", style_body), Paragraph("25.5901 dB", style_body), Paragraph("0.5952", style_body), Paragraph("0.0580", style_body), Paragraph("0.93 ms / img", style_body), Paragraph("18.4K", style_body)],
        [Paragraph("<b>Final Dual-Branch Model</b>", style_body_bold), Paragraph("<b>24.6575 dB</b>", style_body_bold), Paragraph("<b>0.7352</b>", style_body_bold), Paragraph("<b>0.0591</b>", style_body_bold), Paragraph("<b>2.00 ms / img</b>", style_body_bold), Paragraph("<b>20.8K</b>", style_body_bold)],
    ]
    t_res = Table(results_data, colWidths=[162, 110, 110, 100, 130, 100])
    t_res.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1c2656")),
        ('BACKGROUND', (0,1), (-1,-2), c_card_bg),
        ('BACKGROUND', (0,3), (-1,3), colors.HexColor("#162a50")),
        ('BOX', (0,3), (-1,3), 1.5, c_green),
        ('GRID', (0,0), (-1,-1), 1, c_border),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_res)
    story.append(Spacer(1, 10))
    
    p_tech = Paragraph(
        "<b>TECHNOLOGY STACK & HARDWARE SPECIFICATION:</b><br/>"
        "• <b>Software Stack</b>: Python 3.10+, NumPy, SciPy, Scikit-Image, OpenCV, LPIPS evaluation, PyTorch / SciPy engine.<br/>"
        "• <b>Local Hardware Benchmark</b>: Intel(R) UHD Graphics 770 / Intel CPU Execution Engine.<br/>"
        "• <b>Metric Highlight</b>: <b>SSIM: 0.7352 — +0.1400 absolute gain over Phase 2 baseline (0.5952)</b>.",
        style_body
    )
    p_perf = Paragraph(
        "<b>PERFORMANCE & RELIABILITY SUMMARY:</b><br/>"
        "• <b>Model Forward Latency</b>: <b>2.00 ms / image</b> (500 FPS throughput).<br/>"
        "• <b>End-to-End Latency</b>: <b>6.26 ms / image</b> (159.6 FPS disk-to-disk).<br/>"
        "• <b>Official Test Execution</b>: <b>400 / 400 test predictions validated (0 NaN, 0 Inf)</b>.<br/>"
        "• <b>Primary Impact</b>: Substantially improves structural line recovery while maintaining ultra-fast inference.",
        style_body
    )
    t_s5_bot = Table([[p_tech, p_perf]], colWidths=[350, 352])
    t_s5_bot.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
        ('BOX', (0,0), (-1,-1), 1, c_border),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_s5_bot)
    
    # =========================================================================
    # SLIDE 6: GITHUB REPOSITORY, RESEARCH & REFERENCES
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("GitHub Repository, Research & References", style_title))
    story.append(Paragraph("Reproducible Source Code, Unit Tests & Academic Foundations", style_subtitle))
    
    p_github = Paragraph(
        "<b>GITHUB REPOSITORY & REPRODUCIBILITY:</b><br/>"
        "• <b>Repository Link</b>: <font color='#00ff66'><u>https://github.com/soham0777/KLA-Semiconductor-Image-Restoration</u></font><br/>"
        "• <b>Repository Package</b>: Contains reproducible training script (`train.py`), standalone inference engine (`inference.py`), evaluation script (`evaluate.py`), final checkpoint (`best_model.npz`), unit test suite (`tests/`), and frozen config (`configs/final.yaml`).<br/>"
        "• <b>Prototype / Simulation Video</b>: <i>Prototype / simulation video: To be added</i><br/><br/>"
        "<b>DATA & INTELLECTUAL PROPERTY NOTICE:</b><br/>"
        "<i>The competition dataset and official test predictions are not redistributed in the repository. The repository contains the team's original implementation, documentation, and reproducibility assets, subject to competition and third-party rights.</i>",
        style_body
    )
    
    p_refs = Paragraph(
        "<b>RESEARCH FOUNDATIONS & ACADEMIC REFERENCES:</b><br/>"
        "1. <b>Structural Similarity Index (SSIM)</b>:<br/>"
        "   Wang et al., <i>'Image Quality Assessment: From Error Visibility to Structural Similarity'</i>, IEEE TIP 2004.<br/>"
        "2. <b>Perceptual Metric (LPIPS)</b>:<br/>"
        "   Zhang et al., <i>'The Unreasonable Effectiveness of Deep Features as a Perceptual Metric'</i>, CVPR 2018.<br/>"
        "3. <b>Restoration Architecture References</b>:<br/>"
        "   Chen et al., <i>'Simple Baselines for Image Restoration'</i> (NAFNet), ECCV 2022.<br/>"
        "   Zamir et al., <i>'Restormer: Efficient Transformer for High-Resolution Image Restoration'</i>, CVPR 2022.<br/>"
        "4. <b>Competition Dataset Access</b>:<br/>"
        "   Dataset accessed via official SEMICON India Hackathon 2026 portal (not redistributed).",
        style_body
    )
    
    t_s6 = Table([[p_github, p_refs]], colWidths=[360, 342])
    t_s6.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
        ('BOX', (0,0), (-1,-1), 1, c_border),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(t_s6)
    
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[SUCCESS] Saved final submission PDF: {output_pdf}")
    return output_pdf

if __name__ == "__main__":
    create_presentation_pptx()
    build_pdf_presentation()
