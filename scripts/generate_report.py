"""Stage 08: generate PDF report.

What: Creates a professional PDF report from saved predictions and figures.
Why: Research outputs need portable reporting for review and communication.
Expected outputs: outputs/reports/neural_signal_report.pdf.
Next dependency: none; final reporting artifact.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import load_config, get_paths
from neurosignal.database import load_predictions, save_report_record
from neurosignal.reporting import generate_pdf_report

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    preds = load_predictions(paths.database, limit=500)
    figures = list(paths.figures.glob("*.png")) + list(paths.explanations.glob("*.png"))
    report_path = paths.reports / "neural_signal_report.pdf"
    generate_pdf_report(preds, report_path, figures=figures[:5])
    save_report_record(report_path, paths.database)
    print(f"Generated report: {report_path}")
