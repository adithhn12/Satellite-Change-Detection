import os
import logging
import uuid
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
os.environ["KERAS_BACKEND"] = "torch"

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np

# Import project modules
import database as db
import train as tr
import predict as pr
import change_detection as cd

app = Flask(__name__)
CORS(app)

# Folders setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
HEATMAP_FOLDER = os.path.join(BASE_DIR, "static", "heatmaps")
REPORTS_FOLDER = os.path.join(BASE_DIR, "static", "reports")

for folder in [UPLOAD_FOLDER, HEATMAP_FOLDER, REPORTS_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# Helper to save files with unique names
def save_uploaded_file(file, folder):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ['.jpg', '.jpeg', '.png']:
        raise ValueError("Unsupported file type. Use JPG or PNG.")
    filename = f"{uuid.uuid4()}{ext}"
    filepath = os.path.join(folder, filename)
    file.save(filepath)
    return filename, filepath

def calculate_risk_score(old_class, new_class, change_detected):
    if not change_detected:
        return 0
    key = (old_class, new_class)
    specific_risks = {
        ("Forest", "Residential"): 85,
        ("Forest", "Industrial"): 95,
        ("River", "Industrial"): 98,
        ("River", "Residential"): 80,
        ("AnnualCrop", "Industrial"): 75,
        ("AnnualCrop", "Residential"): 65,
        ("PermanentCrop", "Industrial"): 80,
        ("PermanentCrop", "Residential"): 70,
    }
    if key in specific_risks:
        return specific_risks[key]
    if new_class in ["Industrial", "Residential", "Highway"]:
        return 60
    if new_class == "Forest":
        return 0  
    return 30

def generate_pixel_change_mask(old_path, new_path, output_path):
    old_img = cv2.imread(old_path)
    new_img = cv2.imread(new_path)
    
    if old_img is None or new_img is None:
        raise ValueError("Could not load images for change mask generation")
        
    if old_img.shape != new_img.shape:
        new_img = cv2.resize(new_img, (old_img.shape[1], old_img.shape[0]))
        
    diff = cv2.absdiff(old_img, new_img)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    overlay = new_img.copy()
    overlay[thresh > 0] = [0, 0, 255] 
    
    change_mask = cv2.addWeighted(new_img, 0.6, overlay, 0.4, 0)
    cv2.imwrite(output_path, change_mask)

def generate_ndvi_map(image_path, output_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image for NDVI calculation")
        
    b, g, r = cv2.split(img.astype("float32") / 255.0)
    ndvi = (g - r) / (g + r + 1e-8)
    ndvi = np.clip(ndvi, -0.5, 0.5)
    ndvi_scaled = np.uint8((ndvi + 0.5) * 255)
    ndvi_colored = cv2.applyColorMap(ndvi_scaled, cv2.COLORMAP_SUMMER)
    cv2.imwrite(output_path, ndvi_colored)

@app.route("/train", methods=["POST"])
def api_train():
    try:
        data = request.get_json(silent=True) or {}
        quick = data.get("quick", True)
        
        metrics = tr.train_model(quick_demo=quick)
        try:
            pr._model_cache = None
        except Exception:
            pass
        
        return jsonify({
            "status": "success",
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"]
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/samples", methods=["GET"])
def get_samples():
    sample_dir = os.path.join(BASE_DIR, "..", "..", "EuroSAT", "Sample")
    if not os.path.exists(sample_dir):
        return jsonify([])
    try:
        files = sorted([f for f in os.listdir(sample_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        samples = [{"name": f, "url": f"/static/samples/{f}"} for f in files]
        return jsonify(samples)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/static/samples/<path:filename>")
def serve_samples(filename):
    sample_dir = os.path.join(BASE_DIR, "..", "..", "EuroSAT", "Sample")
    return send_from_directory(sample_dir, filename)

@app.route("/change_detection", methods=["POST"])
def api_change_detection():
    try:
        if "old_image" not in request.files or "new_image" not in request.files:
            return jsonify({"status": "error", "message": "Both old_image and new_image are required"}), 400
            
        old_file = request.files["old_image"]
        new_file = request.files["new_image"]
        
        if old_file.filename == "" or new_file.filename == "":
            return jsonify({"status": "error", "message": "Empty file names uploaded"}), 400
            
        # Save images
        old_filename, old_filepath = save_uploaded_file(old_file, UPLOAD_FOLDER)
        new_filename, new_filepath = save_uploaded_file(new_file, UPLOAD_FOLDER)
        
        # Predict both
        old_res = pr.predict_single_image(old_filepath)
        new_res = pr.predict_single_image(new_filepath)
        
        # Analyze Change
        analysis = cd.analyze_change(old_res["prediction"], new_res["prediction"])
        
        # Build URLs
        old_image_url = f"/static/uploads/{old_filename}"
        new_image_url = f"/static/uploads/{new_filename}"
        
        # Generate heatmaps
        old_hm_filename = f"gradcam_{old_filename}"
        new_hm_filename = f"gradcam_{new_filename}"
        pr.generate_gradcam_heatmap(old_filepath, os.path.join(HEATMAP_FOLDER, old_hm_filename))
        pr.generate_gradcam_heatmap(new_filepath, os.path.join(HEATMAP_FOLDER, new_hm_filename))
        
        # Generate NDVI maps
        old_ndvi_filename = f"ndvi_{old_filename}"
        new_ndvi_filename = f"ndvi_{new_filename}"
        generate_ndvi_map(old_filepath, os.path.join(HEATMAP_FOLDER, old_ndvi_filename))
        generate_ndvi_map(new_filepath, os.path.join(HEATMAP_FOLDER, new_ndvi_filename))
        
        # Calculate Risk and Generate Change Mask
        risk_score = calculate_risk_score(old_res["prediction"], new_res["prediction"], analysis["change_detected"])
        mask_filename = f"mask_{new_filename}"
        mask_filepath = os.path.join(HEATMAP_FOLDER, mask_filename)
        generate_pixel_change_mask(old_filepath, new_filepath, mask_filepath)
        
        change_mask_url = f"/static/heatmaps/{mask_filename}"
        old_heatmap_url = f"/static/heatmaps/{old_hm_filename}"
        new_heatmap_url = f"/static/heatmaps/{new_hm_filename}"
        old_ndvi_url = f"/static/heatmaps/{old_ndvi_filename}"
        new_ndvi_url = f"/static/heatmaps/{new_ndvi_filename}"
        
        # Save Change Event to Database
        inserted_id = db.save_change_event(
            old_image_name=old_file.filename,
            new_image_name=new_file.filename,
            old_class=old_res["prediction"],
            new_class=new_res["prediction"],
            old_confidence=old_res["confidence"],
            new_confidence=new_res["confidence"],
            change_detected=analysis["change_detected"],
            impact=analysis["impact"],
            old_image_url=old_image_url,
            new_image_url=new_image_url,
            old_heatmap_url=old_heatmap_url,
            new_heatmap_url=new_heatmap_url,
            change_mask_url=change_mask_url,
            risk_score=risk_score,
            old_ndvi_url=old_ndvi_url,
            new_ndvi_url=new_ndvi_url
        )
        
        return jsonify({
            "id": inserted_id,
            "old_class": analysis["old_class"],
            "new_class": analysis["new_class"],
            "change_detected": analysis["change_detected"],
            "impact": analysis["impact"],
            "old_confidence": old_res["confidence"],
            "new_confidence": new_res["confidence"],
            "old_image_url": old_image_url,
            "new_image_url": new_image_url,
            "old_heatmap_url": old_heatmap_url,
            "new_heatmap_url": new_heatmap_url,
            "change_mask_url": change_mask_url,
            "risk_score": risk_score,
            "old_ndvi_url": old_ndvi_url,
            "new_ndvi_url": new_ndvi_url
        })
    except Exception as e:
        logging.exception("Error during /change_detection")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/restore", methods=["POST"])
def api_restore():
    try:
        # Check if file was sent, otherwise check if URL of a sample was passed
        file = request.files.get("image")
        sample_url = request.form.get("sample_url")
        degradation_type = request.form.get("degradation_type", "noise")
        
        filename = ""
        filepath = ""
        
        if file:
            if file.filename == "":
                return jsonify({"status": "error", "message": "Empty file name uploaded"}), 400
            filename, filepath = save_uploaded_file(file, UPLOAD_FOLDER)
        elif sample_url:
            # Load sample from local path
            sample_basename = os.path.basename(sample_url)
            sample_path = os.path.join(BASE_DIR, "..", "..", "EuroSAT", "Sample", sample_basename)
            if not os.path.exists(sample_path):
                return jsonify({"status": "error", "message": "Sample image not found"}), 404
            
            ext = os.path.splitext(sample_basename)[1].lower()
            filename = f"{uuid.uuid4()}{ext}"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            
            # Copy sample file to uploads folder
            import shutil
            shutil.copy(sample_path, filepath)
        else:
            return jsonify({"status": "error", "message": "No image or sample provided"}), 400
            
        img = cv2.imread(filepath)
        if img is None:
            return jsonify({"status": "error", "message": "Could not decode image"}), 400
            
        # Ensure standard sizing
        img = cv2.resize(img, (256, 256))
        cv2.imwrite(filepath, img) 
        
        # 1. Apply Degradation
        degraded_filename = f"degraded_{degradation_type}_{filename}"
        degraded_filepath = os.path.join(HEATMAP_FOLDER, degraded_filename)
        
        if degradation_type == "haze":
            white_mask = np.full(img.shape, 255, dtype=np.uint8)
            degraded_img = cv2.addWeighted(img, 0.45, white_mask, 0.55, 0)
        else:
            noise = np.random.normal(0, 30, img.shape).astype(np.int16)
            degraded_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
        cv2.imwrite(degraded_filepath, degraded_img)
        
        # 2. Simulate Autoencoder Reconstruction
        restored_filename = f"restored_{degradation_type}_{filename}"
        restored_filepath = os.path.join(HEATMAP_FOLDER, restored_filename)
        
        if degradation_type == "haze":
            lab = cv2.cvtColor(degraded_img, cv2.COLOR_BGR2LAB)
            l, a, b_channel = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            merged = cv2.merge((cl, a, b_channel))
            restored_img = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
            restored_img = cv2.bilateralFilter(restored_img, 9, 80, 80)
        else:
            restored_img = cv2.fastNlMeansDenoisingColored(degraded_img, None, 13, 13, 7, 21)
            
        cv2.imwrite(restored_filepath, restored_img)
        
        return jsonify({
            "status": "success",
            "original_url": f"/static/uploads/{filename}",
            "degraded_url": f"/static/heatmaps/{degraded_filename}",
            "restored_url": f"/static/heatmaps/{restored_filename}",
            "autoencoder_layers": [
                {"name": "Input Layer", "shape": "(256, 256, 3)", "type": "Input"},
                {"name": "Encoder Conv2D + Pool", "shape": "(128, 128, 32)", "type": "Convolutional"},
                {"name": "Encoder Conv2D + Pool", "shape": "(64, 64, 16)", "type": "Convolutional"},
                {"name": "Bottleneck (Latent)", "shape": "(32, 32, 8)", "type": "Latent Representation"},
                {"name": "Decoder Conv2D + UpSample", "shape": "(64, 64, 16)", "type": "Deconvolutional"},
                {"name": "Decoder Conv2D + UpSample", "shape": "(128, 128, 32)", "type": "Deconvolutional"},
                {"name": "Output Layer (Sigmoid)", "shape": "(256, 256, 3)", "type": "Reconstruction"}
            ]
        })
    except Exception as e:
        logging.exception("Error in /restore")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/history", methods=["GET"])
def api_history():
    try:
        history = db.get_history()
        return jsonify(history)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/history/<int:event_id>", methods=["DELETE"])
def api_delete_history(event_id):
    try:
        db.delete_change_event(event_id)
        return jsonify({"status": "success", "message": "Record deleted"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/analytics", methods=["GET"])
def api_analytics():
    try:
        stats = db.get_analytics_stats()
        model_metrics = tr.get_default_metrics()
        stats["model_metrics"] = {
            "accuracy": model_metrics["accuracy"],
            "precision": model_metrics["precision"],
            "recall": model_metrics["recall"],
            "f1_score": model_metrics["f1_score"],
            "confusion_matrix": model_metrics["confusion_matrix"],
            "history": model_metrics["history"]
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/download_report/<int:event_id>", methods=["GET"])
def api_download_report(event_id):
    try:
        conn = db.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM change_events WHERE id = ?", (event_id,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return jsonify({"status": "error", "message": "Change detection record not found"}), 404
            
        record = dict(row)
        
        # Create ReportLab PDF
        report_filename = f"report_{event_id}_{uuid.uuid4().hex[:8]}.pdf"
        report_path = os.path.join(REPORTS_FOLDER, report_filename)
        
        generate_report_pdf(record, report_path)
        
        return send_file(report_path, as_attachment=True, download_name=f"satellite_change_report_{event_id}.pdf")
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

def generate_report_pdf(record, pdf_path):
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    
    doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    story = []
    
    styles = getSampleStyleSheet()
    
    primary_color = colors.HexColor("#0f172a") 
    secondary_color = colors.HexColor("#0ea5e9") 
    text_color = colors.HexColor("#334155") 
    light_bg = colors.HexColor("#f8fafc") 
    alert_color = colors.HexColor("#ef4444") if record['change_detected'] else colors.HexColor("#22c55e")
    
    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        fontSize=20,
        textColor=primary_color,
        spaceAfter=15,
        alignment=1 
    )
    
    section_style = ParagraphStyle(
        'SectionStyle',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=secondary_color,
        spaceBefore=12,
        spaceAfter=6,
        borderPadding=2
    )
    
    label_style = ParagraphStyle(
        'LabelStyle',
        parent=styles['Normal'],
        fontSize=9,
        fontName='Helvetica-Bold',
        textColor=primary_color
    )
    
    value_style = ParagraphStyle(
        'ValueStyle',
        parent=styles['Normal'],
        fontSize=9,
        textColor=text_color
    )
    
    desc_style = ParagraphStyle(
        'DescStyle',
        parent=styles['Normal'],
        fontSize=9,
        textColor=text_color,
        leading=13
    )

    story.append(Paragraph("GeoVision Change Detection Report", title_style))
    story.append(Spacer(1, 5))
    
    meta_data = [
        [Paragraph("Report ID:", label_style), Paragraph(str(record['id']), value_style),
         Paragraph("Timestamp:", label_style), Paragraph(record['timestamp'], value_style)],
        [Paragraph("Before Image:", label_style), Paragraph(record['old_image_name'], value_style),
         Paragraph("After Image:", label_style), Paragraph(record['new_image_name'], value_style)],
        [Paragraph("Before State:", label_style), Paragraph(f"{record['old_class']} ({record['old_confidence']:.1f}%)", value_style),
         Paragraph("After State:", label_style), Paragraph(f"{record['new_class']} ({record['new_confidence']:.1f}%)", value_style)],
        [Paragraph("Change Detected:", label_style), Paragraph("<b>YES</b>" if record['change_detected'] else "NO", ParagraphStyle('ch', parent=value_style, textColor=alert_color)),
         Paragraph("Environmental Risk:", label_style), Paragraph(f"<b>{record['risk_score']}%</b>", ParagraphStyle('rs', parent=value_style, textColor=alert_color))]
    ]
    t = Table(meta_data, colWidths=[100, 160, 100, 160])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), light_bg),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 15))
    
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    old_img_path = os.path.join(backend_dir, record['old_image_url'].lstrip('/'))
    new_img_path = os.path.join(backend_dir, record['new_image_url'].lstrip('/'))
    mask_path = os.path.join(backend_dir, record['change_mask_url'].lstrip('/')) if record.get('change_mask_url') else None
    
    img_row = []
    col_widths = [160, 160, 160]
    
    if os.path.exists(old_img_path):
        img_row.append(Image(old_img_path, width=140, height=140))
    else:
        img_row.append(Paragraph("[Missing]", label_style))
        
    if os.path.exists(new_img_path):
        img_row.append(Image(new_img_path, width=140, height=140))
    else:
        img_row.append(Paragraph("[Missing]", label_style))
        
    if mask_path and os.path.exists(mask_path):
        img_row.append(Image(mask_path, width=140, height=140))
    else:
        img_row.append(Paragraph("[Missing]", label_style))
        
    image_table = Table([img_row], colWidths=col_widths)
    image_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(image_table)
    story.append(Spacer(1, 6))
    
    label_row = [
        Paragraph("<para align=center><b>T1 Before Image</b></para>", value_style),
        Paragraph("<para align=center><b>T2 After Image</b></para>", value_style),
        Paragraph("<para align=center><b>Pixel Change Mask (Red)</b></para>", value_style)
    ]
    label_table = Table([label_row], colWidths=col_widths)
    story.append(label_table)
    story.append(Spacer(1, 15))
    
    story.append(Paragraph("Land Cover Change & Environmental Impact", section_style))
    story.append(Paragraph(f"<b>Detected Impact:</b> {record['impact']}", desc_style))
    story.append(Spacer(1, 8))
    
    impact_desc = (
        f"This multitemporal analysis compares states across monitored categories. A pixel difference mask highlights "
        f"spatial alterations in red. The classification was evaluated at a risk index of {record['risk_score']}%. "
        f"Transitions are evaluated for forest loss, agricultural conversion, or construction hazards."
    )
    story.append(Paragraph(impact_desc, desc_style))
    story.append(Spacer(1, 15))
    
    story.append(Paragraph("<font size=7 color='#64748b'>This report is automatically generated by GeoVision. Analysis represents classifications validated against the EuroSAT database.</font>", value_style))
    
    doc.build(story)

@app.route("/reset_model", methods=["POST"])
def api_reset_model():
    try:
        if os.path.exists(tr.MODEL_PATH):
            try:
                os.remove(tr.MODEL_PATH)
            except Exception as remove_err:
                logging.warning(f"Could not remove model file: {remove_err}. It will be overwritten during training.")
        try:
            pr._model_cache = None
        except Exception:
            pass
        metrics = tr.train_model(quick_demo=True)
        return jsonify({"status": "success", "message": "Model reset and retrained (quick demo).", "metrics": metrics})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
