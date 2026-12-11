"""Check page geometry, actual PDF text sizes, and text/image bounds."""
from pathlib import Path
import hashlib
import json
import pdfplumber

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'output/pdf/assignment4_report.pdf'
checks=[]
with pdfplumber.open(path) as pdf:
    assert len(pdf.pages)==10, f'Expected 10 pages, found {len(pdf.pages)}'
    for n,page in enumerate(pdf.pages,1):
        assert abs(page.width-612)<.01 and abs(page.height-792)<.01
        sizes=sorted({round(c['size'],3) for c in page.chars})
        assert all(abs(v-12)<.02 for v in sizes), (n,sizes)
        violations=[]
        for c in page.chars:
            if c.get('text','').strip() and (c['x0']<71.9 or c['x1']>540.1 or c['top']<71.9 or c['bottom']>720.1):
                violations.append({k:c[k] for k in ['text','x0','x1','top','bottom']})
        assert not violations,(n,violations[:5])
        for im in page.images:
            assert im['x0']>=72 and im['x1']<=540 and im['top']>=72 and im['bottom']<=720
        text=page.extract_text() or ''
        assert '\ufffd' not in text and 'Traceback' not in text
        assert 'References:' not in text and '[1]' not in text and '[2]' not in text
        assert not any(c.get('text','').strip() and c['top']>710 for c in page.chars), 'Unexpected footer text'
        checks.append({'page':n,'size_points':[page.width,page.height],
                       'native_text_font_sizes':sizes,'text_within_one_inch_margins':True,
                       'images_within_one_inch_margins':True})
result={'pages':checks,'page_count':10,'automated_checks_passed':True,
        'pdf_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'footer_and_references_removed':True,
        'raster_plot_typography_source':'reports/figures/typography.json',
        'visual_inspection':'Required separately after the latest PDF render'}
(ROOT/'reports/pdf_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
