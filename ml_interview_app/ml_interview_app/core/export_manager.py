"""
Export Module - Generate PDF, DOCX, and TXT study guides
"""
import os
from datetime import datetime
from pathlib import Path


def export_to_txt(sections: dict, filepath: str, selected_section=None) -> bool:
    """Export all questions to a structured TXT file."""
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("   ML MÜLAKat Hazırlık Rehberi\n")
            f.write(f"   Oluşturulma: {datetime.now().strftime('%d.%m.%Y %H:%M')}\n")
            f.write("=" * 70 + "\n\n")

            for sec_key, section in sections.items():
                if selected_section and sec_key != selected_section:
                    continue
                f.write(f"\n{'='*60}\n")
                f.write(f"{section['icon']} {section['title'].upper()}\n")
                f.write(f"{'='*60}\n\n")

                for topic in section.get("topics", []):
                    f.write(f"\n[{topic['id']}] {topic['title']}\n")
                    f.write(f"Zorluk: {topic['difficulty']} | Etiketler: {', '.join(topic['tags'])}\n")
                    f.write("-" * 40 + "\n")
                    f.write("TEORİ:\n")
                    # Clean markdown from theory
                    theory = topic['theory'].replace("**", "").replace("*", "")
                    f.write(theory + "\n\n")
                    f.write("SORULAR:\n")
                    for i, q in enumerate(topic.get("questions", []), 1):
                        f.write(f"\nS{i}: {q['q']}\n")
                        f.write(f"C{i}: {q['a']}\n")
                    f.write("\n")
        return True
    except Exception as e:
        print(f"TXT export error: {e}")
        return False


def export_to_docx(sections: dict, filepath: str, selected_section=None) -> bool:
    """Export to DOCX format."""
    try:
        from docx import Document
        from docx.shared import Pt, RGBColor, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        doc = Document()

        # Title
        title = doc.add_heading("ML Mülakat Hazırlık Rehberi", 0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        date_para = doc.add_paragraph(f"Oluşturulma: {datetime.now().strftime('%d.%m.%Y %H:%M')}")
        date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph()

        for sec_key, section in sections.items():
            if selected_section and sec_key != selected_section:
                continue

            doc.add_heading(f"{section['icon']} {section['title']}", level=1)

            for topic in section.get("topics", []):
                doc.add_heading(f"{topic['id']} - {topic['title']}", level=2)

                # Metadata
                meta = doc.add_paragraph()
                meta.add_run(f"Zorluk: ").bold = True
                meta.add_run(topic['difficulty'])
                meta.add_run(f" | Etiketler: ")
                meta.add_run(", ".join(topic['tags']))

                # Theory
                theory_head = doc.add_paragraph()
                run = theory_head.add_run("📚 Teori:")
                run.bold = True
                theory_text = topic['theory'].replace("**", "").replace("*", "")
                doc.add_paragraph(theory_text)

                # Questions
                q_head = doc.add_paragraph()
                run = q_head.add_run("❓ Sorular:")
                run.bold = True

                for i, q in enumerate(topic.get("questions", []), 1):
                    q_para = doc.add_paragraph()
                    q_para.add_run(f"S{i}: {q['q']}").bold = True
                    a_para = doc.add_paragraph()
                    a_para.add_run(f"C: ").bold = True
                    a_para.add_run(q['a'])

                doc.add_paragraph()

        doc.save(filepath)
        return True
    except Exception as e:
        print(f"DOCX export error: {e}")
        return False


def export_quiz_results(results: list, filepath: str) -> bool:
    """Export quiz results to TXT."""
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("ML MÜLAKat Quiz Sonuçları\n")
            f.write(f"Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')}\n")
            f.write("=" * 50 + "\n\n")

            correct = sum(1 for r in results if r.get("correct"))
            total = len(results)
            f.write(f"Toplam: {total} soru\n")
            f.write(f"Doğru: {correct}\n")
            f.write(f"Yanlış: {total - correct}\n")
            f.write(f"Başarı: %{correct/total*100:.1f}\n\n")

            for i, r in enumerate(results, 1):
                status = "✓" if r.get("correct") else "✗"
                f.write(f"{status} Soru {i}: {r.get('question', '')}\n")
                f.write(f"   Cevap: {r.get('answer', '')}\n\n")
        return True
    except Exception as e:
        print(f"Quiz export error: {e}")
        return False
