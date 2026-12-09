"""Export the reviewed plain-language script for rehearsal and presentation."""
from pathlib import Path
import json
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

ROOT = Path(__file__).resolve().parents[1]
source = json.loads((ROOT / 'presentation/speaker_script_source.json').read_text())
slides = source['slides']
assert len(slides) == 12 and sum(s['seconds'] for s in slides) == 600
words = sum(len(s['script'].split()) for s in slides)
out = ROOT / 'presentation'
styles = getSampleStyleSheet()
styles.add(ParagraphStyle('Talk', fontName='Helvetica', fontSize=12, leading=17, spaceAfter=9))
styles.add(ParagraphStyle('Cue', fontName='Helvetica-Oblique', fontSize=10, leading=14,
                          textColor=colors.HexColor('#53687c'), spaceAfter=10))
styles['Heading2'].textColor = colors.HexColor('#17293f')
styles['Heading2'].fontSize = 16
styles['Heading2'].leading = 20
md = ['# Ten-minute speaker script: plain-language version', '',
      f'Use slides 1-12. Planned time: 10 minutes. Spoken words: {words}.', '',
      'Read the main paragraphs aloud. Delivery cues are not spoken. Pause when pointing to a chart.', '',
      'Use the timing windows as rehearsal targets. The exact duration depends on your speaking pace.', '']
story = []
for index, slide in enumerate(slides):
    if index and index % 2 == 0:
        story.append(PageBreak())
    if index == 0:
        story += [Paragraph('Ten-minute talk: plain-language script', styles['Title']),
                  Paragraph(f'{words} spoken words. Use slides 1-12. Read the main paragraphs aloud. '
                            'Delivery cues are not spoken. Timing windows are rehearsal targets.', styles['Cue'])]
    title = f"{slide['number']}. {slide['title']} ({slide['time']})"
    md += [f'## {title}', '', f"*Delivery cue: {slide['cue']}*", '', slide['script'], '']
    story += [Paragraph(escape(title), styles['Heading2']),
              Paragraph(escape('Delivery cue: ' + slide['cue']), styles['Cue'])]
    story += [Paragraph(escape(p), styles['Talk']) for p in slide['script'].split('\n\n')]
    story.append(Spacer(1, 12))

def footer(canvas, doc):
    canvas.setFont('Helvetica', 9)
    canvas.setFillColor(colors.HexColor('#53687c'))
    canvas.drawString(45, 25, 'Adaptive Ensemble Learning | Full CIFAR-10 | Plain-language script')
    canvas.drawRightString(567, 25, str(doc.page))

(out / 'Speaker_Script_CIFAR_Full.md').write_text('\n'.join(md))
SimpleDocTemplate(str(out / 'Speaker_Script_CIFAR_Full.pdf'), pagesize=(612, 792),
                  leftMargin=45, rightMargin=45, topMargin=32, bottomMargin=42).build(
                      story, onFirstPage=footer, onLaterPages=footer)
print(json.dumps({'spoken_words': words, 'planned_seconds': 600,
                  'pdf': str(out / 'Speaker_Script_CIFAR_Full.pdf')}))
