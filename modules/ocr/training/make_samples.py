"""Five invented bills in different layouts -> samples/doc1..5.pdf, with the right answers in
samples/answers/docs.json
"""

import json
import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor as C, black, white, grey
from ..numbers import gstin

O = 'outputs/made_samples'
os.makedirs(O + '/answers', exist_ok=True)
W, H = A4
ANS = {}


def gst(b):
    return next(
        b + c for c in '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ' if gstin(b + c) == (b + c, True)
    )


def m(v):
    s = f'{v:.2f}'
    a, d = s.split('.')
    h, t = a[:-3], a[-3:]
    g = []
    while h:
        g.insert(0, h[-2:])
        h = h[:-2]
    return ','.join(g + [t]) + '.' + d


def cv(n, size=A4):
    c = canvas.Canvas(f'{O}/{n}', pagesize=size)
    c.setTitle('Sample bill (invented)')
    return c


def T(c, x, y, s, f='Helvetica', z=9, col=black, r=False, mid=False):
    c.setFont(f, z)
    c.setFillColor(col)
    (c.drawRightString if r else c.drawCentredString if mid else c.drawString)(x, y, str(s))


def foot(c, w=W):
    T(c, w / 2, 14, 'Sample document - invented data', z=6, col=grey, mid=True)
    c.save()


def ans(n, items, **k):
    ANS[n] = dict(fields=k, amounts=[i[-1] for i in items], quantities=[i[1] for i in items])


def lines(L):
    return [(d, q, p, round(q * p, 2)) for d, q, p in L]


B = 'Helvetica-Bold'
# 1: classic boxed Indian tax invoice
I = lines(
    [
        ('Copper Wire 1.5 sq mm (90 m)', 12, 1450),
        ('MCB Switch 32A Double Pole', 20, 385.5),
        ('LED Panel Light 18W', 35, 412),
        ('PVC Conduit Pipe 25mm', 60, 74.25),
    ]
)
s = sum(i[3] for i in I)
t = round(s * 0.09, 2)
G1, G2 = gst('29AAKCM4821Q1Z'), gst('29ABCPR7345L1Z')
tot = round(s + 2 * t, 2)
c = cv('doc1.pdf')
c.rect(30, 60, W - 60, H - 100)
T(c, W / 2, H - 58, 'TAX INVOICE', B, 13, mid=True)
c.line(30, H - 66, W - 30, H - 66)
T(c, 38, H - 84, 'Meridian Electricals Pvt. Ltd.', B, 13)
T(c, 38, H - 98, '14, Industrial Estate Road, Peenya,')
T(c, 38, H - 110, 'Bengaluru, Karnataka 560058')
T(c, 38, H - 122, 'GSTIN: ' + G1)
c.line(W / 2 + 30, H - 66, W / 2 + 30, H - 205)
c.line(30, H - 132, W - 30, H - 132)
for i, (a, b) in enumerate(
    (
        ('Invoice No.', 'MEPL/25-26/0417'),
        ('Dated', '14-Nov-2025'),
        ('Buyer Order No.', 'PO-88213'),
        ('Due Date', '14-Dec-2025'),
    )
):
    T(c, W / 2 + 38, H - 84 - i * 13, a)
    T(c, W / 2 + 130, H - 84 - i * 13, b, B)
T(c, 38, H - 146, 'Bill To:', z=8)
T(c, 38, H - 159, 'Raghav Constructions', B, 10)
T(c, 38, H - 171, '7/2 Lake View Layout, Hebbal,')
T(c, 38, H - 183, 'Bengaluru, Karnataka 560024')
T(c, 38, H - 195, 'GSTIN: ' + G2)
y = H - 205
X = [30, 58, 285, 345, 390, 465, W - 30]
c.line(30, y, W - 30, y)
for x, a in zip((36, 64, 291), ('Sl', 'Description of Goods', 'HSN/SAC')):
    T(c, x, y - 13, a, B, 8.5)
for x, a in zip(X[4:], ('Qty', 'Rate', 'Amount')):
    T(c, x - 5, y - 13, a, B, 8.5, r=True)
c.line(30, y - 19, W - 30, y - 19)
for n, (d, q, p, a) in enumerate(I):
    yy = y - 34 - n * 18
    T(c, 36, yy, n + 1)
    T(c, 64, yy, d)
    T(c, 291, yy, 85369000 + n * 417)
    T(c, 385, yy, q, r=True)
    T(c, 460, yy, m(p), r=True)
    T(c, W - 35, yy, m(a), r=True)
e = y - 115
[c.line(x, y, x, e) for x in X[1:-1]]
c.line(30, e, W - 30, e)
for n, (a, b) in enumerate(
    (
        ('Taxable Value', s),
        ('CGST @ 9%', t),
        ('SGST @ 9%', t),
        ('Total Tax', 2 * t),
        ('Grand Total', tot),
    )
):
    T(c, 390, e - 16 - n * 15, a, B if n == 4 else 'Helvetica', 9.5)
    T(c, W - 35, e - 16 - n * 15, m(b), B if n == 4 else 'Helvetica', 9.5, r=True)
T(c, 38, 96, 'Bank: Canara Bank   A/C No: 1234500098765   IFSC: CNRB0001234', z=8)
T(c, W - 38, 74, 'Authorised Signatory', z=8, r=True)
foot(c)
ans(
    'doc1.pdf',
    I,
    invoice_number='MEPL/25-26/0417',
    date='14-Nov-2025',
    due_date='14-Dec-2025',
    po_number='PO-88213',
    seller_name='Meridian Electricals Pvt. Ltd.',
    seller_address='14, Industrial Estate Road, Peenya, Bengaluru, Karnataka 560058',
    seller_tax_id=G1,
    buyer_name='Raghav Constructions',
    buyer_address='7/2 Lake View Layout, Hebbal, Bengaluru, Karnataka 560024',
    buyer_tax_id=G2,
    subtotal=s,
    tax=2 * t,
    total=tot,
)
# 2: modern, coloured banner
I = lines(
    [
        ('Brand identity design', 1, 1800),
        ('Website landing page', 2, 650),
        ('Social media templates', 10, 45),
    ]
)
s = sum(i[3] for i in I)
d = 250.0
t = round((s - d) * 0.2, 2)
tot = s - d + t
c = cv('doc2.pdf')
c.setFillColor(C('#1F4E5F'))
c.rect(0, H - 110, W, 110, stroke=0, fill=1)
T(c, 40, H - 62, 'Northlight Studio', B, 22, white)
T(c, W - 40, H - 58, 'INVOICE', 'Helvetica', 24, white, r=True)
T(c, W - 40, H - 78, '#NS-2071', 'Helvetica', 11, white, r=True)
for x, L in (
    (40, ('FROM', 'Northlight Studio', '22 Harbour Lane, Bristol BS1 4RW', 'VAT No: GB294817365')),
    (230, ('BILLED TO', 'Fern & Oak Interiors', '9 Mill Street, Bath BA1 2QF')),
    (430, ('DATE ISSUED', '03 October 2025', '', 'DUE DATE', '02 November 2025')),
):
    for n, a in enumerate(L):
        T(
            c,
            x,
            H - 145 - n * 14,
            a,
            B if n == 0 or (n == 3 and x == 430) else 'Helvetica',
            8 if n == 0 else 9.5,
            C('#5B7C87') if n == 0 or (n == 3 and x == 430) else black,
        )
y = H - 250
[
    T(c, x, y, a, B, 9, C('#1F4E5F'), r=x > 300)
    for x, a in ((40, 'Service'), (350, 'Hours / Units'), (450, 'Price'), (W - 40, 'Total'))
]
c.setStrokeColor(C('#1F4E5F'))
c.line(40, y - 7, W - 40, y - 7)
c.setStrokeColor(C('#CCCCCC'))
for n, (a, q, p, z) in enumerate(I):
    yy = y - 28 - n * 28
    T(c, 40, yy, a, z=10.5)
    T(c, 350, yy, q, z=10.5, r=True)
    T(c, 450, yy, f'£{p:,.2f}', z=10.5, r=True)
    T(c, W - 40, yy, f'£{z:,.2f}', z=10.5, r=True)
    c.line(40, yy - 10, W - 40, yy - 10)
y -= 135
for n, (a, b) in enumerate(
    (('Subtotal', f'£{s:,.2f}'), ('Discount', f'-£{d:,.2f}'), ('VAT (20%)', f'£{t:,.2f}'))
):
    T(c, 380, y - n * 18, a, z=10)
    T(c, W - 40, y - n * 18, b, z=10, r=True)
c.setFillColor(C('#1F4E5F'))
c.rect(365, y - 76, W - 365 - 30, 28, stroke=0, fill=1)
T(c, 380, y - 66, 'Amount Due', B, 12, white)
T(c, W - 40, y - 66, f'£{tot:,.2f}', B, 12, white, r=True)
foot(c)
ans(
    'doc2.pdf',
    I,
    invoice_number='NS-2071',
    date='03 October 2025',
    due_date='02 November 2025',
    seller_name='Northlight Studio',
    seller_address='22 Harbour Lane, Bristol BS1 4RW',
    seller_tax_id='GB294817365',
    buyer_name='Fern & Oak Interiors',
    buyer_address='9 Mill Street, Bath BA1 2QF',
    subtotal=s,
    discount=d,
    tax=t,
    total=tot,
)
# 3: sidebar layout, serif, European numbers
I = lines(
    [
        ('Espresso machine service', 1, 320),
        ('Replacement gasket set', 4, 18.75),
        ('Descaling solution 5L', 6, 24.9),
        ('On-site labour', 3, 85),
    ]
)
s = round(sum(i[3] for i in I), 2)
t = round(s * 0.19, 2)
tot = round(s + t, 2)
eu = lambda v: f'{v:,.2f}'.replace(',', '#').replace('.', ',').replace('#', '.')
c = cv('doc3.pdf')
c.setFillColor(C('#EFEAE2'))
c.rect(0, 0, 175, H, stroke=0, fill=1)
R, RB = 'Times-Roman', 'Times-Bold'
T(c, 20, H - 60, 'Kessler', RB, 20)
T(c, 20, H - 80, 'Kaffeetechnik GmbH', RB, 12)
[
    T(c, 20, H - 105 - n * 13, a, R, 10)
    for n, a in enumerate(('Lindenweg 48', '50674 Koeln', 'Germany', '', 'VAT ID: DE318274659'))
]
[
    T(c, 20, H - 230 - n * 32, a, RB, 9, C('#8A6D3B')) or T(c, 20, H - 243 - n * 32, b, R, 11)
    for n, (a, b) in enumerate(
        (
            ('Invoice number', 'R-10582'),
            ('Invoice date', '21.08.2025'),
            ('Payment due', '04.09.2025'),
        )
    )
]
T(c, 200, H - 60, 'Invoice', RB, 26)
T(c, 200, H - 95, 'Customer', RB, 9, C('#8A6D3B'))
[
    T(c, 200, H - 110 - n * 13, a, RB if n == 0 else R, 11)
    for n, a in enumerate(('Cafe Morgenrot', 'Hauptstrasse 112', '53111 Bonn'))
]
y = H - 200
[
    T(c, x, y, a, RB, 10, r=x > 330)
    for x, a in ((200, 'Description'), (400, 'Qty'), (475, 'Unit price'), (W - 30, 'Amount'))
]
c.line(200, y - 6, W - 30, y - 6)
for n, (a, q, p, z) in enumerate(I):
    yy = y - 24 - n * 20
    T(c, 200, yy, a, R, 11)
    T(c, 400, yy, q, R, 11, r=True)
    T(c, 475, yy, eu(p), R, 11, r=True)
    T(c, W - 30, yy, eu(z), R, 11, r=True)
y -= 120
c.line(350, y + 14, W - 30, y + 14)
for n, (a, b) in enumerate((('Net amount', s), ('VAT 19%', t), ('Total EUR', tot))):
    T(c, 360, y - n * 18, a, RB if n == 2 else R, 11)
    T(c, W - 30, y - n * 18, eu(b), RB if n == 2 else R, 11, r=True)
foot(c)
ans(
    'doc3.pdf',
    I,
    invoice_number='R-10582',
    date='21.08.2025',
    due_date='04.09.2025',
    seller_name='Kessler Kaffeetechnik GmbH',
    seller_address='Lindenweg 48 50674 Koeln Germany',
    seller_tax_id='DE318274659',
    buyer_name='Cafe Morgenrot',
    buyer_address='Hauptstrasse 112 53111 Bonn',
    subtotal=s,
    tax=t,
    total=tot,
)
# 4: purchase order
I = lines(
    [
        ('A4 Copier Paper 75 GSM', 50, 262),
        ('Whiteboard Marker Set', 24, 118.5),
        ('Office Chair Mesh Back', 8, 4350),
        ('Steel Filing Cabinet', 2, 9875),
    ]
)
s = sum(i[3] for i in I)
t = round(s * 0.18, 2)
tot = round(s + t, 2)
G1, G2 = gst('27AACCV9032B1Z'), gst('27AAHFS6120K1Z')
c = cv('doc4.pdf')
T(c, 40, H - 55, 'PURCHASE ORDER', 'Courier-Bold', 18)
c.setLineWidth(2)
c.line(40, H - 63, W - 40, H - 63)
c.setLineWidth(0.5)
F = 'Courier'
FB = 'Courier-Bold'
[
    T(c, 40, H - 82 - n * 13, a, F, 10)
    for n, a in enumerate(('PO Number: VTX-PO-5519', 'Date: 05/12/2025'))
]
for x, L in (
    (
        40,
        (
            'Buyer:',
            'Vertex Infotech Ltd',
            '301 Orion Towers, Baner Road,',
            'Pune 411045',
            'GSTIN ' + G2,
        ),
    ),
    (
        320,
        (
            'Supplier:',
            'Shree Office Supplies',
            '18 Laxmi Road, Sadashiv Peth,',
            'Pune 411030',
            'GSTIN ' + G1,
        ),
    ),
):
    [T(c, x, H - 125 - n * 13, a, FB if n < 2 else F, 9.5) for n, a in enumerate(L)]
y = H - 215
c.setFillColor(C('#333333'))
c.rect(40, y - 6, W - 80, 18, stroke=0, fill=1)
[
    T(c, x, y, a, FB, 9.5, white, r=x > 300)
    for x, a in (
        (46, 'Code'),
        (110, 'Item'),
        (340, 'Qty'),
        (440, 'Unit Price'),
        (W - 46, 'Line Total'),
    )
]
for n, (a, q, p, z) in enumerate(I):
    yy = y - 24 - n * 18
    T(c, 46, yy, f'OS-{204 + n * 31}', F, 9.5)
    T(c, 110, yy, a, F, 9.5)
    T(c, 340, yy, q, F, 9.5, r=True)
    T(c, 440, yy, m(p), F, 9.5, r=True)
    T(c, W - 46, yy, m(z), F, 9.5, r=True)
    c.line(40, yy - 6, W - 40, yy - 6)
y -= 118
[
    T(c, 440, y - n * 16, a, FB if n == 2 else F, 10, r=True)
    or T(c, W - 46, y - n * 16, m(b), FB if n == 2 else F, 10, r=True)
    for n, (a, b) in enumerate((('Sub Total:', s), ('IGST 18%:', t), ('TOTAL INR:', tot)))
]
T(c, 40, y - 80, 'Delivery within 10 days of order. Payment terms: 30 days.', F, 9)
foot(c)
ans(
    'doc4.pdf',
    I,
    po_number='VTX-PO-5519',
    date='05/12/2025',
    seller_name='Shree Office Supplies',
    seller_address='18 Laxmi Road, Sadashiv Peth, Pune 411030',
    seller_tax_id=G1,
    buyer_name='Vertex Infotech Ltd',
    buyer_address='301 Orion Towers, Baner Road, Pune 411045',
    buyer_tax_id=G2,
    subtotal=s,
    tax=t,
    total=tot,
)
# 5: narrow restaurant bill
I = lines(
    [
        ('Paneer Butter Masala', 1, 285),
        ('Garlic Naan', 4, 55),
        ('Veg Biryani', 2, 240),
        ('Sweet Lassi', 3, 90),
        ('Gulab Jamun', 2, 70),
    ]
)
s = sum(i[3] for i in I)
sv = round(s * 0.05, 2)
t = round(s * 0.025, 2)
tot = round(s + sv + 2 * t, 2)
G1 = gst('19AAQFT5567D1Z')
w, h = 226, 420
c = cv('doc5.pdf', (w, h))
y = h - 28
T(c, w / 2, y, 'TANDOOR JUNCTION', 'Courier-Bold', 13, mid=True)
[
    T(c, w / 2, y - 14 - n * 11, a, F, 8, mid=True)
    for n, a in enumerate(('42 Park Street, Kolkata 700016', 'GSTIN: ' + G1, 'Ph: 033 4000 0000'))
]
y -= 52
ds = lambda y: T(c, 10, y, '-' * 43, F, 8)
ds(y)
T(c, 10, y - 12, 'Bill No: 7734', F, 8.5)
T(c, w - 10, y - 12, '19/12/2025 20:41', F, 8.5, r=True)
T(c, 10, y - 24, 'Table: 12', F, 8.5)
ds(y - 34)
y -= 46
[
    T(c, x, y, a, FB, 8.5, r=x > 100)
    for x, a in ((10, 'Item'), (135, 'Qty'), (172, 'Rate'), (w - 10, 'Amt'))
]
ds(y - 10)
for n, (a, q, p, z) in enumerate(I):
    yy = y - 24 - n * 14
    T(c, 10, yy, a, F, 8.5)
    T(c, 135, yy, q, F, 8.5, r=True)
    T(c, 172, yy, f'{p:.2f}', F, 8.5, r=True)
    T(c, w - 10, yy, f'{z:.2f}', F, 8.5, r=True)
y -= 24 + 5 * 14
ds(y)
for n, (a, b) in enumerate(
    (('Sub Total', s), ('Service Charge 5%', sv), ('CGST 2.5%', t), ('SGST 2.5%', t))
):
    T(c, 10, y - 14 - n * 13, a, F, 8.5)
    T(c, w - 10, y - 14 - n * 13, f'{b:.2f}', F, 8.5, r=True)
ds(y - 66)
T(c, 10, y - 82, 'TOTAL', 'Courier-Bold', 13)
T(c, w - 10, y - 82, f'Rs.{tot:.2f}', 'Courier-Bold', 13, r=True)
T(c, w / 2, y - 106, 'Thank you! Visit again', F, 8.5, mid=True)
foot(c, w)
ans(
    'doc5.pdf',
    I,
    invoice_number='7734',
    date='19/12/2025',
    seller_name='TANDOOR JUNCTION',
    seller_address='42 Park Street, Kolkata 700016',
    seller_tax_id=G1,
    subtotal=s,
    tax=2 * t,
    total=tot,
)
json.dump(ANS, open(f'{O}/answers/docs.json', 'w'), indent=2, ensure_ascii=False)
print('made', len(ANS), 'bills in', os.path.abspath(O))
