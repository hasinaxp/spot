"""Synthetic business documents with exact labels: page image, text segments (quads) and a field
tag for every word.
"""

import random
import glob
import math
import datetime as dt
import functools
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from ..fields import FIELDS, CHARS

FI = {f: i for i, f in enumerate(FIELDS)}
R = random
from faker import Faker

FK = [Faker('en_IN'), Faker('en_IN'), Faker('en_US'), Faker('en_GB')]
NOUN = (
    'Cable,Mouse,Keyboard,Monitor,Chair,Desk,Paper A4,Printer Ink,Toner Cartridge,Router,'
    'Switch 8 Port,LED Bulb,Steel Pipe,Cement Bag,Copper Wire,Bearing,Gasket,Pump,Valve,'
    'Laptop Stand,USB Hub,Web Hosting,Consulting Services,Design Work,Annual Maintenance,'
    'Software License,Freight Charges,Installation,Rice Basmati,Wheat Flour,Cooking Oil,'
    'Green Tea,Coffee,Milk,Sugar,Biscuits,Soap,Shampoo,Notebook,Pen Set,Stapler,'
    'File Folder,Cotton Shirt,Denim Jeans,Shoes,Handbag,Chicken Burger,French Fries,'
    'Veg Pizza,Masala Dosa,Paneer Tikka,Cold Drink,Mineral Water,Ice Cream,Tablet 500mg,'
    'Syringe,Gloves,Face Mask,Battery AA,Adapter 12V,Hard Disk 1TB,SSD 512GB,RAM 8GB,'
    'Camera,Tripod,Speaker,Headphone,Screw M6,Bolt,Nut,Paint,Brush,Drill Bit,'
    'Safety Helmet,Tape Roll,Carton Box,Labour Charges,Data Entry,Cloud Storage,'
    'Training Session,Audit Fee,Transport'
).split(',')
ADJ = (
    'Premium,Heavy Duty,Wireless,Standard,Industrial,Small,Large,Medium,Blue,Black,White,'
    'Red,Pro,Classic,Organic,Fresh,Digital,Portable,Stainless,Deluxe,Mini,Ultra,Economy,'
    'Special,Imported,Monthly,Quarterly'
).split(',')
SUF = [
    'Pvt Ltd',
    'Pvt. Ltd.',
    'Private Limited',
    'LLP',
    'Enterprises',
    'Traders',
    '& Sons',
    'Industries',
    'Solutions',
    'Technologies',
    'Inc.',
    'LLC',
    'Ltd',
    'Corp.',
    'GmbH',
    'Store',
    'Mart',
    'Agencies',
    'Restaurant',
    'SDN BHD',
    '& Co.',
    'Services',
    'Hardware',
    'Trading',
]


def ch(*a):
    return R.choice(a)


def company():
    f = R.choice(FK)
    s = (
        ch(
            f.last_name(),
            f.last_name() + ' ' + f.last_name(),
            f.city(),
            f.last_name()
            + ' '
            + ch('Global', 'Tech', 'Foods', 'Electro', 'Auto', 'Med', 'Agro', 'Office'),
            ''.join(R.choices('ABCDEFGHIJKLMNOPRSTV', k=R.randint(2, 4))),
        )
        + ' '
        + R.choice(SUF)
    )
    return s.upper() if R.random() < 0.35 else s


def address():
    a = [q.strip(' ,') for q in R.choice(FK).address().replace('\n', ', ').split(',') if q.strip()]
    out, cur = [], ''
    for q in a:
        if cur and len(cur) + len(q) > R.randint(20, 42):
            out.append(cur + ',')
            cur = q
        else:
            cur = (cur + ', ' + q) if cur else q
    out.append(cur + ch('', '.'))
    return [clean(o) for o in out[:4]]


def clean(s):
    return ' '.join(''.join(c if c in CHARS else ' ' for c in s).split())


def gstin():
    L = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    return (
        f'{R.randint(1,37):02d}'
        + ''.join(R.choices(L, k=5))
        + f'{R.randint(0,9999):04d}'
        + R.choice(L)
        + str(R.randint(1, 9))
        + 'Z'
        + R.choice(L + '0123456789')
    )


def taxid():
    return ch(
        gstin(),
        gstin(),
        gstin(),
        f'{R.randint(100,999)}-{R.randint(10,99)}-{R.randint(1000,9999)}',
        f'GB{R.randint(10**8,10**9-1)}',
        f'{R.randint(10,99)}-{R.randint(10**6,10**7-1)}',
        f'{R.randint(10**11,10**12-1)}',
    )


def code():
    n = R.randint(1, 10 ** R.randint(3, 8))
    return ch(
        f'INV-{n}',
        f'INV{n:05d}',
        f'{n:06d}',
        f'{ch("A","B","SI","TX","GST","BL","CS","TD")}{ch("/","-","")}'
        f'{R.randint(20,26)}-{R.randint(20,27)}/{n%9999}',
        f'#{n}',
        f'{R.randint(2018,2026)}/{n%99999:04d}',
        f'{ch("TD","PEGIV","OR","KL")}{R.randint(10**6,10**9)}',
    )


def date():
    d = dt.date(2015, 1, 1) + dt.timedelta(days=R.randint(0, 4300))
    return d, R.choice(
        [
            '%d/%m/%Y',
            '%d-%m-%Y',
            '%m/%d/%Y',
            '%d %b %Y',
            '%d-%b-%Y',
            '%B %d, %Y',
            '%b %d, %Y',
            '%Y-%m-%d',
            '%d.%m.%Y',
            '%d/%m/%y',
            '%d %B %Y',
            '%d-%b-%y',
        ]
    )


def indian(x, d=2):
    s = f'{x:.{d}f}'
    i, _, f = s.partition('.')
    h, t = i[:-3], i[-3:]
    g = []
    while h:
        g.insert(0, h[-2:])
        h = h[:-2]
    return ','.join(g + [t]) + ('.' + f if f else '')


def money_fmt():
    k = R.random()
    sym = ch('', '', '', '₹', 'Rs. ', 'Rs.', 'INR ', '$', '$ ', '€', '£', 'RM ', 'USD ')
    f = (
        indian
        if ('₹' in sym or 'R' in sym[:1] or 'INR' in sym or (sym == '' and k < 0.4))
        else ((lambda x: f'{x:,.2f}') if k < 0.85 else (lambda x: f'{x:.2f}'))
    )
    if R.random() < 0.2:
        g = ch('.', ' ', '', '.')
        # 1.234,56 / 1 234,56
        f = lambda x: f'{x:,.2f}'.replace('.', '#').replace(',', g).replace('#', ',')
    if R.random() < 0.06:
        f = lambda x: f'{round(x):,}'.replace(',', ch('.', ','))
    return f, sym


@functools.lru_cache(1)
def fonts():
    fs = []
    for f in sorted(glob.glob('gf/**/*.ttf', recursive=True)):
        if any(b in f for b in ('Italic', 'Thin', 'ExtraLight', 'MajorMono', 'Black')):
            continue
        try:
            t = ImageFont.truetype(f, 24)
            if t.getmask('0').getbbox() is None or bytes(t.getmask('A')) == bytes(
                t.getmask('\uffff')
            ):
                continue
        except Exception:
            continue
        fs.append(
            (
                f,
                bytes(t.getmask('₹')) != bytes(t.getmask('\uffff'))
                and t.getmask('₹').getbbox() is not None,
                'mono' in f.lower()
                or any(
                    k in f.lower()
                    for k in (
                        'courier',
                        'cousine',
                        'vt323',
                        'inconsolata',
                        'sourcecode',
                        'anonymous',
                    )
                ),
            )
        )
    return fs


@functools.lru_cache(4096)
def font(p, s, wght=None):
    f = ImageFont.truetype(p, s)
    if wght and '[' in p:
        try:
            f.set_variation_by_axes(
                [
                    wght if a['name'] in (b'Weight', 'Weight') else a['default']
                    for a in f.get_variation_axes()
                ]
            )
        except Exception:
            pass
    return f


class Page:
    def __init__(s, w, h, rupee=False, mono=None):
        s.w, s.h = w, h
        s.im = Image.new('L', (w, h), R.randint(238, 255))
        s.d = ImageDraw.Draw(s.im)
        s.seg = []
        fs = [
            f for f in fonts() if (f[1] or not rupee) and (mono is None or f[2] == mono)
        ] or fonts()
        s.f1 = R.choice(fs)[0]
        s.f2 = R.choice(fs)[0] if R.random() < 0.3 else s.f1
        s.ink = R.randint(0, 70)

    def text(s, x, y, runs, size, bold=False, right=None, center=None, ink=None, head=False):
        """runs: [(text, field)]; returns (x_end, y_end)"""
        if isinstance(runs, str):
            runs = [(runs, 'O')]
        runs = [(clean(t), f) for t, f in runs if clean(t)]
        if not runs:
            return x, y
        f = font(s.f2 if head else s.f1, max(9, int(size)), 700 if bold else 400)
        t = ' '.join(r[0] for r in runs)
        b = f.getbbox(t)
        W = b[2] - b[0]
        if right is not None:
            x = right - W
        if center is not None:
            x = center - W / 2
        x = max(4, x)
        while x + W > s.w - 4 and len(t) > 4:  # keep it on the page: drop trailing words
            q = runs[-1][0].split(' ')
            if len(q) > 1:
                runs[-1] = (' '.join(q[:-1]), runs[-1][1])
            elif len(runs) > 1:
                runs.pop()
            else:
                break
            t = ' '.join(r[0] for r in runs)
            b = f.getbbox(t)
            W = b[2] - b[0]
        if y + b[3] > s.h - 4:
            return x, y
        for _ in range(3):  # never print over existing text
            hit = [
                g['box']
                for g in s.seg
                if g['box'][0] < x + W + 4
                and g['box'][2] > x - 4
                and g['box'][1] < y + b[3]
                and g['box'][3] > y + b[1]
            ]
            if not hit:
                break
            x = max(q[2] for q in hit) + 10
        if hit or x + W > s.w - 2:
            return x, y + size * 1.3
        s.d.text((x - b[0], y), t, font=f, fill=s.ink if ink is None else ink)
        if bold and '[' not in f.path and R.random() < 0.5:
            s.d.text((x - b[0] + 1, y), t, font=f, fill=s.ink if ink is None else ink)
        s.seg.append(
            dict(
                text=t,
                tags=[FI[fl] for q, fl in runs for _ in q.split(' ')],
                box=[x, y + b[1], x + W, y + b[3]],
            )
        )
        return x + W, y + size * 1.3

    def line(s, *a, w=None):
        s.d.line(a, fill=R.choice([s.ink, 120]), width=w or R.choice([1, 1, 2]))


def rows_of_items(n, fm, up=False):
    it = []
    for _ in range(n):
        d = (
            ' '.join(R.choice(FK[2:]).words(R.randint(1, 9))).capitalize()
            if R.random() < 0.15
            else (
                R.choice(FK).catch_phrase()
                if R.random() < 0.1
                else ch('', R.choice(ADJ) + ' ')
                + ch(
                    R.choice(NOUN),
                    R.choice(NOUN),
                    R.choice(NOUN)
                    + ' '
                    + ch('with', 'for', 'and', '&')
                    + ' '
                    + R.choice(ADJ)
                    + ' '
                    + R.choice(NOUN),
                )
                + ch(
                    '',
                    '',
                    ' '
                    + ch(
                        '1kg',
                        '500ml',
                        'x10',
                        'Type C',
                        '2 Pack',
                        '- ' + R.choice(ADJ),
                        '10mm',
                        '(Set)',
                        f'Model {R.randint(10,999)}',
                    ),
                )
            )
        )
        q = ch(1, 1, 2, 3, 5, 10, R.randint(1, 200))
        p = round(10 ** R.uniform(0.4, 4.3), ch(0, 1, 2))
        it.append(
            dict(
                d=d.upper() if up else d,
                q=q,
                p=p,
                a=round(q * p, 2),
                hsn=(
                    str(R.randint(1000, 99999999))
                    if R.random() < 0.5
                    else str(R.randint(1000, 9999))
                ),
            )
        )
    return it


LAB = dict(
    invoice_number=[
        'Invoice No',
        'Invoice No.',
        'Invoice #',
        'Invoice Number',
        'Bill No',
        'Inv No',
        'Tax Invoice No',
        'Receipt No',
        'Document No',
        'Ref No',
        'Invoice',
    ],
    date=['Date', 'Invoice Date', 'Date of Issue', 'Bill Date', 'Dated', 'Issued', 'Dt'],
    due_date=['Due Date', 'Payment Due', 'Due', 'Pay By'],
    po_number=['PO No', 'P.O. #', 'PO Number', 'Order No', 'Purchase Order', 'Buyer Order No'],
    tax_id=['GSTIN', 'GST No', 'GSTIN/UIN', 'GST Reg No', 'Tax ID', 'VAT No', 'GST ID', 'PAN/GST'],
    subtotal=[
        'Subtotal',
        'Sub Total',
        'Taxable Value',
        'Net Amount',
        'Total Before Tax',
        'Taxable Amount',
    ],
    total=[
        'Total',
        'Grand Total',
        'Amount Due',
        'Total Amount',
        'Net Payable',
        'TOTAL',
        'Balance Due',
        'Invoice Total',
        'Total Due',
        'Bill Amount',
        'Total (Incl. Tax)',
    ],
    discount=['Discount', 'Less Discount', 'Disc.'],
    buyer=[
        'Bill To',
        'Billed To',
        'Buyer',
        'Client',
        'Customer',
        'Sold To',
        'Consignee',
        'M/s',
        'To',
        'Ship To',
    ],
)


def sep():
    return ch(':', ':', ' :', '', '.', ' -')


def kv(p, x, y, lab, val, field, size, gap=None, bold=False, right=None):
    l = R.choice(LAB[lab]) + sep()
    if gap:
        p.text(x, y, l, size, bold)
        (
            p.text(x + gap, y, [(val, field)], size)
            if right is None
            else p.text(0, y, [(val, field)], size, bold, right=right)
        )
    else:
        p.text(x, y, [(l, 'O'), (val, field)], size, bold)
    return y + size * R.uniform(1.3, 1.7)


def totals(items):
    sub = round(sum(i['a'] for i in items), 2)
    disc = round(sub * ch(0.05, 0.1, 0.02), 2) if R.random() < 0.2 else 0
    r = ch(0, 5, 12, 18, 18, 28, 20, 10, 6)
    tax = round((sub - disc) * r / 100, 2)
    return sub, disc, r, tax, round(sub - disc + tax, 2)


def total_lines(t, fm, sym):
    sub, disc, r, tax, tot = t
    L = []
    if R.random() < 0.85:
        L.append((R.choice(LAB['subtotal']), sym * (R.random() < 0.5) + fm(sub), 'subtotal'))
    if disc:
        L.append((R.choice(LAB['discount']), ch('-', '', '(-) ') + fm(disc), 'discount'))
    if r:
        k = R.random()
        if k < 0.4:
            L += [
                (f'CGST {ch("@ ", "")}{r/2:g}%', fm(tax / 2), 'O'),
                (f'SGST {ch("@ ", "")}{r/2:g}%', fm(tax / 2), 'O'),
            ] + ([(ch('Total Tax', 'Tax Amount', 'Total GST'), fm(tax), 'tax')])
        else:
            L.append(
                (
                    ch(
                        f'IGST @ {r}%',
                        f'GST {r}%',
                        f'VAT ({r}%)',
                        f'Tax {r}%',
                        'Tax',
                        'GST',
                        'Sales Tax',
                    ),
                    fm(tax),
                    'tax',
                )
            )
    if R.random() < 0.15:
        L.append((ch('Round Off', 'Rounding Adj'), ch('0.00', '-0.20', '0.40'), 'O'))
    L.append((R.choice(LAB['total']), sym + fm(tot), 'total'))
    return L


def invoice():
    w = R.randint(1000, 1240)
    h = int(w * R.uniform(1.25, 1.45))
    fm, sym = money_fmt()
    p = Page(w, h, '₹' in sym, None if R.random() < 0.85 else True)
    s = R.uniform(15, 22)
    m = R.randint(35, 90)
    y = R.randint(30, 80)
    po = R.random() < 0.15
    items = rows_of_items(R.choice([1, 2, 3, 4, 5, 6, 8, 10, 14]), fm, R.random() < 0.2)
    sell, buy = company(), ch(company(), company(), R.choice(FK).name())
    d, df = date()
    title = (
        ch('PURCHASE ORDER', 'Purchase Order')
        if po
        else ch(
            'INVOICE',
            'TAX INVOICE',
            'Tax Invoice',
            'Invoice',
            'BILL',
            'Proforma Invoice',
            'BILL OF SUPPLY',
            'CASH MEMO',
        )
    )
    tl = R.random()
    side = R.random() < 0.5  # seller left / meta right, or swapped
    if tl < 0.35:
        p.text(0, y, title, s * R.uniform(1.3, 2.4), True, center=w / 2, head=True)
        y += s * 3.2
    elif tl < 0.8:
        p.text(0, y, title, s * R.uniform(1.5, 2.6), True, right=w - m, head=True)
    if R.random() < 0.25:
        x0 = m
        p.d.rectangle([m, y, m + 90, y + 60], outline=120, width=2)
        y += 70
    lx, rx = (m, int(w * R.uniform(0.55, 0.66)))
    yl = y + R.randint(0, 20)
    yr = y + R.randint(50, 90)

    def party(x, y, name, lab, who):
        if lab:
            y = p.text(x, y, lab + sep(), s, R.random() < 0.6)[1]
        y = p.text(
            x,
            y,
            [(name, who + '_name')],
            s * (R.uniform(1, 1.6) if who == 'seller' else 1),
            R.random() < 0.6,
        )[1]
        for a in address():
            y = p.text(x, y, [(a, who + '_address')], s)[1]
        if R.random() < 0.3:
            y = p.text(x, y, ch('Phone: ', 'Ph: ', 'Tel ') + clean(R.choice(FK).phone_number()), s)[
                1
            ]
        if R.random() < 0.25:
            y = p.text(x, y, ch('Email: ', '') + R.choice(FK).email(), s)[1]
        if R.random() < 0.75:
            y = kv(p, x, y, 'tax_id', taxid(), who + '_tax_id', s)
        for _ in range(ch(0, 0, 0, 1, 1, 2)):
            y = p.text(
                x,
                y,
                ch(
                    f'IBAN: {ch("GB","DE","FR","IN")}{R.randint(10,99)}'
                    f'{"".join(R.choices("ABCDEFGHJKLMNPQRSTWXYZ", k=4))}'
                    f'{R.randint(10**13,10**14-1)}',
                    f'PAN: {gstin()[2:12]}',
                    f'State Code: {R.randint(1,37)}',
                    f'CIN: U{R.randint(10000,99999)}MH{R.randint(1990,2022)}'
                    f'PTC{R.randint(10**5,10**6-1)}',
                    f'A/C No: {R.randint(10**9,10**12)}',
                    f'Contact: {clean(FK[0].name())}',
                    f'www.{FK[2].domain_name()}',
                    f'SWIFT: {"".join(R.choices("ABCDEFGHIJKLMNOP", k=8))}',
                    f'FSSAI: {R.randint(10**13,10**14-1)}',
                ),
                s,
            )[1]
        return y

    def meta(x, y):
        g = R.choice([None, int(w * 0.16)])
        F = [('invoice_number', code()), ('date', d.strftime(df))]
        if R.random() < 0.5:
            F.append(('due_date', (d + dt.timedelta(days=R.randint(5, 60))).strftime(df)))
        if po or R.random() < 0.3:
            F.append(('po_number', ch('PO-', '', 'PO/') + str(R.randint(100, 999999))))
        if po:
            F = [f for f in F if f[0] != 'invoice_number']
        if R.random() < 0.3:
            R.shuffle(F)
        if R.random() < 0.15 and len(F) <= 4:  # header table: label above value
            xx = m
            yy = max(yl, y) + 5
            for f, v in F:
                p.text(xx, yy, R.choice(LAB[f]), s * 0.9)
                p.text(xx, yy + s * 1.4, [(v, f)], s)
                xx += int((w - 2 * m) / len(F))
            return yy + s * 3
        for f, v in F:
            y = kv(p, x, y, f, v, f, s, g)
        return y

    blab = R.choice(LAB['buyer'])
    k = R.random()
    if k < 0.45:
        yl = party(lx, yl, sell, ch(None, None, 'Seller', 'From', 'Supplier'), 'seller') + s
        yr = meta(rx, yr)
        y = max(yl, yr) + s * 0.5
        y = party(m, y, buy, blab, 'buyer')
    elif k < 0.8:
        yr = meta(ch(m, rx), yr)
        y = max(yr, y) + s * 1.5
        a, b = (lx, rx - 40)
        (a, b) = (a, b) if side else (b, a)
        y = max(
            party(a, y, sell, ch('Seller', 'From', 'Supplier', 'Sold By', 'Vendor'), 'seller'),
            party(b, y, buy, blab, 'buyer'),
        )
    else:
        y0 = y
        y = p.text(0, y + 20, [(sell, 'seller_name')], s * 1.7, True, center=w / 2, head=True)[1]
        for a in address():
            y = p.text(0, y, [(a, 'seller_address')], s, center=w / 2)[1]
        y = (
            p.text(
                0,
                y,
                [(R.choice(LAB['tax_id']) + ':', 'O'), (taxid(), 'seller_tax_id')],
                s,
                center=w / 2,
            )[1]
            + s
        )
        p.line(m, y, w - m, y)
        y += s
        y = max(party(m, y, buy, blab, 'buyer'), meta(rx, y))
    y += s * R.uniform(1, 2)
    cols = (
        [('sn', 0.05), ('desc', R.uniform(0.3, 0.42))]
        + ([('hsn', 0.11)] if R.random() < 0.5 else [])
        + [('q', 0.09)]
        + ([('um', 0.07)] if R.random() < 0.25 else [])
        + [('p', 0.13)]
        + ([('dc', 0.08)] if R.random() < 0.12 else [])
        + [('a', 0.15)]
        + ([('tp', 0.08)] if R.random() < 0.3 else [])
        + ([('ta', 0.11)] if R.random() < 0.15 else [])
        + ([('gr', 0.14)] if R.random() < 0.25 else [])
    )
    trate = ch(5, 10, 12, 18, 18, 20)
    if R.random() < 0.2:
        cols = [c for c in cols if c[0] != 'sn']
    if R.random() < 0.12:
        cols = [c for c in cols if c[0] != 'p']
    if R.random() < 0.15:
        i = [c[0] for c in cols].index('q')
        cols.insert(1 if cols[0][0] == 'sn' else 0, cols.pop(i))
    T = sum(c[1] for c in cols)
    xs = [m]
    for c in cols:
        xs.append(xs[-1] + (w - 2 * m) * c[1] / T)
    H = dict(
        sn=['S.No', '#', 'No.', 'Sr'],
        desc=['Description', 'Item', 'Particulars', 'Description of Goods', 'Product', 'Service'],
        hsn=['HSN', 'HSN/SAC', 'Code', 'SKU'],
        q=['Qty', 'Quantity', 'QTY', 'Units'],
        p=['Rate', 'Unit Price', 'Price', 'Net price'],
        a=[
            'Amount',
            'Total',
            'Net worth',
            'Line Total',
            'Amount (INR)',
            'Taxable Value',
            'Net Amount',
            'Value',
        ],
        um=['Unit', 'UM', 'UOM', 'Per'],
        dc=['Disc', 'Disc %'],
        tp=['GST %', 'VAT %', 'Tax %', 'VAT [%]', 'GST Rate', 'Tax'],
        ta=['Tax Amt', 'GST Amt', 'VAT'],
        gr=['Gross', 'Gross Amount', 'Total', 'Total Incl. Tax', 'Gross Total'],
    )
    rh = s * R.uniform(1.5, 2.3)
    top = y
    grid = R.random()
    dark = R.random() < 0.3
    if dark:
        p.d.rectangle([m, y - 4, w - m, y + rh - 6], fill=R.randint(20, 110))
    ra = R.random() < 0.75

    def cell(i, y, runs, bold=False, ink=None):
        c = cols[i][0]
        if c in ('q', 'p', 'a', 'dc', 'tp', 'ta', 'gr') and ra:
            p.text(0, y, runs, s, bold, right=xs[i + 1] - 8, ink=ink)
        else:
            p.text(xs[i] + 6, y, runs, s, bold, ink=ink)

    hs = R.random() < 0.5
    for i, c in enumerate(cols):
        t = R.choice(H[c[0]])
        cell(i, y, t.upper() if hs else t, R.random() < 0.7, 250 if dark else None)
    y += rh
    ssym = sym if R.random() < 0.3 else ''
    tps = ch('%', '%', ' %', '', '.00%')
    F = dict(hsn='item_code', q='item_qty', p='item_price', a='item_amount')
    qf = ch('{}', '{}', '{}.00', '{},00', '{} Nos', '{} pcs')
    um = ch('each', 'Nos', 'pcs', 'kg', 'box', 'NOS', 'Hrs')
    shade = R.random() < 0.2
    for n, it in enumerate(items):
        if y > h - 330:
            break
        if shade and n % 2 == 0:
            p.d.rectangle([m, y - 4, w - m, y + rh - 6], fill=R.randint(215, 235))
        if grid < 0.5:
            p.line(m, y - 5, w - m, y - 5, w=1)
        ex = 0
        for i, (c, _) in enumerate(cols):
            if c == 'sn':
                cell(i, y, str(n + 1) + ch('', '.'))
            elif c == 'desc':
                W = it['d'].split(' ')
                f = font(p.f1, int(s), 400)
                L = [[]]
                for q in W:
                    if L[-1] and f.getlength(' '.join(L[-1] + [q])) > xs[i + 1] - xs[i] - 14:
                        L.append([])
                    L[-1].append(q)
                for j, l in enumerate(L[:3]):
                    cell_y = y + j * s * 1.25
                    p.text(
                        xs[i] + 6,
                        cell_y,
                        (
                            (
                                [(l[0], 'item_desc_first')]
                                + ([(' '.join(l[1:]), 'item_desc')] if l[1:] else [])
                            )
                            if j == 0
                            else [(' '.join(l), 'item_desc')]
                        ),
                        s,
                    )
                ex = (min(len(L), 3) - 1) * s * 1.25
            elif c == 'um':
                cell(i, y, um)
            elif c == 'dc':
                cell(i, y, ch('0', '0%', '0.00', '-'))
            elif c == 'tp':
                cell(i, y, f'{trate}' + tps)
            elif c == 'ta':
                cell(i, y, fm(it['a'] * trate / 100))
            elif c == 'gr':
                cell(i, y, ssym + fm(it['a'] * (1 + trate / 100)))
            else:
                v = (
                    it['hsn']
                    if c == 'hsn'
                    else qf.format(it['q']) if c == 'q' else ssym + fm(it[c])
                )
                cell(i, y, [(v, F[c])])
        items[n]['ok'] = 1
        y += rh + ex
    items = [i for i in items if 'ok' in i]
    p.line(m, y - 4, w - m, y - 4)
    if grid < 0.3:
        for x in xs:
            p.line(x, top - 5, x, y - 4, w=1)
    y += s * 0.6
    lx = int(w * R.uniform(0.5, 0.62))
    T3 = totals(items)
    L3 = total_lines(T3, fm, sym)
    if R.random() < 0.2:  # summary as a table: net / tax / gross columns
        sub, _, rr, tax, tot = T3
        tot = round(sub + tax, 2)
        X4 = [w - m - 6 - k * (w - 2 * m) * R.uniform(0.17, 0.2) for k in (3, 2, 1, 0)]
        y += s
        if R.random() < 0.5:
            y = (
                p.text(m, y, ch('Summary', 'SUMMARY', 'Tax Summary', 'Totals'), s * 1.2, True)[1]
                + s * 0.4
            )
        for x, t in zip(
            X4,
            (
                ch('Tax %', 'VAT [%]', 'GST Rate', 'Rate'),
                ch('Net worth', 'Taxable', 'Net', 'Taxable Value'),
                ch('VAT', 'Tax', 'GST', 'Tax Amount'),
                ch('Gross worth', 'Total', 'Gross', 'Gross Amount'),
            ),
        ):
            p.text(0, y, t, s, True, right=x)
        y += rh
        if R.random() < 0.75:
            for x, t in zip(X4, (f'{rr}%', fm(sub), fm(tax), fm(tot))):
                p.text(0, y, t, s, right=x)
            y += rh
        p.text(X4[0] - s * 9, y, ch('Total', 'TOTAL', 'Total:'), s, True)
        [
            p.text(0, y, [(sym + fm(v), f)], s, True, right=x)
            for x, v, f in zip(X4[1:], (sub, tax, tot), ('subtotal', 'tax', 'total'))
        ]
        y += rh
        L3 = []
    for l, v, f in L3:
        b = f == 'total' and R.random() < 0.8
        z = s * (R.uniform(1, 1.4) if b else 1)
        p.text(lx, y, l + ch(':', '', ''), z, b)
        p.text(0, y, [(v, f)], z, b, right=w - m - 6)
        y += z * 1.6
    y += s
    foot = [
        'Terms & Conditions',
        'Payment due within 30 days.',
        'Thank you for your business!',
        'Bank: ' + ch('HDFC Bank', 'State Bank of India', 'ICICI Bank', 'Chase'),
        'A/C No: ' + str(R.randint(10**9, 10**13)),
        'IFSC: HDFC000' + str(R.randint(1000, 9999)),
        'Authorised Signatory',
        'This is a computer generated invoice.',
        'E. & O.E.',
        'Goods once sold will not be taken back.',
        'Amount in words: ' + ch('Rupees', '') + ' Five Thousand Two Hundred Only',
        'Subject to ' + R.choice(FK).city() + ' Jurisdiction',
    ]
    for t in R.sample(foot, R.randint(1, 7)):
        y = p.text(ch(m, m, m, lx), y, t, s * R.uniform(0.8, 1))[1]
    return p


def receipt():
    w = R.randint(480, 720)
    it = rows_of_items(R.choice([1, 2, 3, 4, 6, 9]), None, R.random() < 0.6)
    fm, sym = money_fmt()
    s = R.uniform(17, 25)
    h = int(s * 1.5 * (24 + 2.2 * len(it))) + 60
    p = Page(w, h, '₹' in sym, R.random() < 0.65)
    m = R.randint(12, 40)
    y = R.randint(15, 60)
    c = w / 2
    d, df = date()
    ctr = R.random() < 0.8
    C = lambda y, r, z=s, b=False: p.text(m, y, r, z, b, center=c if ctr else None)[1]
    y = C(y, [(company(), 'seller_name')], s * R.uniform(1, 1.5), R.random() < 0.5)
    for a in address():
        y = C(y, [(a, 'seller_address')])
    if R.random() < 0.4:
        y = C(y, 'Tel: ' + clean(R.choice(FK).phone_number()))
    if R.random() < 0.6:
        y = C(y, [(R.choice(LAB['tax_id']) + ch(':', ' :', ''), 'O'), (taxid(), 'seller_tax_id')])
    if R.random() < 0.6:
        y = C(y + 5, ch('TAX INVOICE', 'CASH RECEIPT', 'RECEIPT', 'Cash Bill'), s, True)
    y += s * 0.5
    g = R.choice([None, None, int(w * 0.35)])
    if R.random() < 0.8:
        y = kv(p, m, y, 'invoice_number', code(), 'invoice_number', s, g)
    tm = f'{R.randint(0,23):02d}:{R.randint(0,59):02d}' + ch(
        '', ':' + f'{R.randint(0,59):02d}', ' PM', ' AM'
    )
    p.text(
        m,
        y,
        [(ch('Date', 'DATE', 'Date/Time', '') + ch(':', ' :', ''), 'O'), (d.strftime(df), 'date')]
        + ([(tm, 'O')] if R.random() < 0.6 else []),
        s,
    )
    y += s * 1.5
    if R.random() < 0.4:
        y = p.text(
            m,
            y,
            ch('Cashier: ', 'Table: ', 'Counter: ') + ch('Admin', '4', 'Manis', '01', 'User 1'),
            s,
        )[1]
    dash = lambda y: (
        p.text(m, y, ch('-', '=', '*', '- ') * int(w / s * 1.3), s)[1]
        if R.random() < 0.3
        else (p.line(m, y + s * 0.5, w - m, y + s * 0.5), y + s)[1]
    )
    y = dash(y)
    two = R.random() < 0.4
    rr = w - m
    if R.random() < 0.5:
        p.text(m, y, ch('Item', 'Description', 'ITEM'), s)
        p.text(0, y, ch('Amount', 'Amt', 'TOTAL', 'RM'), s, right=rr)
        (R.random() < 0.6) and p.text(w * 0.58, y, ch('Qty', 'QTY'), s)
        y += s * 1.5
    style = R.random()
    for i in it:
        W = i['d'].split(' ')
        D = [(W[0], 'item_desc_first')] + ([(' '.join(W[1:]), 'item_desc')] if W[1:] else [])
        if two:
            y = p.text(m, y, D, s)[1]
            p.text(
                m + 20,
                y,
                [
                    (str(i['q']), 'item_qty'),
                    (ch('x', 'X', '@', '*'), 'O'),
                    (fm(i['p']), 'item_price'),
                ],
                s,
            )
            p.text(0, y, [(fm(i['a']), 'item_amount')], s, right=rr)
        elif style < 0.5:
            p.text(m, y, [(str(i['q']) + ch('', 'x', ''), 'item_qty')], s)
            p.text(
                m + s * 2.6,
                y,
                D[:1] + [(' '.join(D[1][0].split()[:2]), 'item_desc')] if D[1:] else D,
                s,
            )
            p.text(0, y, [(fm(i['a']), 'item_amount')], s, right=rr)
        else:
            p.text(m, y, D[:1] + [(' '.join(D[1][0].split()[:1]), 'item_desc')] if D[1:] else D, s)
            p.text(w * 0.6, y, [(str(i['q']), 'item_qty')], s)
            p.text(0, y, [(fm(i['a']), 'item_amount')], s, right=rr)
        y += s * R.uniform(1.35, 1.6)
    y = dash(y)
    t = total_lines(totals(it), fm, sym)
    for l, v, f in t:
        b = f == 'total' and R.random() < 0.7
        z = s * (1.25 if b else 1)
        p.text(m, y, l + ch(':', ''), z, b)
        p.text(0, y, [(v, f)], z, b, right=rr)
        y += z * 1.5
    if R.random() < 0.6:
        p.text(m, y, ch('CASH', 'Cash', 'VISA', 'UPI', 'Tendered'), s)
        p.text(0, y, fm(totals(it)[4] + ch(0, 50)), s, right=rr)
        y += s * 1.5
        p.text(m, y, ch('CHANGE', 'Change'), s)
        p.text(0, y, ch('0.00', '50.00'), s, right=rr)
        y += s * 1.5
    y = C(
        y + 8,
        ch(
            'Thank You! Please Come Again',
            'THANK YOU',
            'Goods sold are not returnable',
            'Have a nice day',
        ),
    )
    p.im = p.im.crop((0, 0, w, min(h, int(y + R.randint(10, 60)))))
    p.h = p.im.height
    return p


def printer(a):
    """real printers: dot matrix, worn or heavy ink, thermal paper with streaks and patchy fading"""
    h, w = a.shape
    k = 255 - a.astype('f4')
    m = R.random()
    if m < 0.3:  # dot matrix
        p = R.uniform(2.6, 4.2)
        gy, gx = np.mgrid[0:h, 0:w].astype('f4')
        d = (0.5 + 0.5 * np.cos(gx * 2 * np.pi / p)) * (0.5 + 0.5 * np.cos(gy * 2 * np.pi / p))
        k = cv2.GaussianBlur(
            cv2.dilate(k, np.ones((2, 2), 'u1'))
            * np.clip(d * R.uniform(1.4, 2.4) + R.uniform(0, 0.3), 0, 1),
            (0, 0),
            R.uniform(0.45, 0.9),
        ) * R.uniform(1.1, 1.6)
    elif m < 0.5:
        k = cv2.erode(k, np.ones(R.choice([(1, 2), (2, 1), (2, 2)]), 'u1'))
        k = cv2.GaussianBlur(k, (0, 0), 0.5) * 1.2  # worn, thin
    elif m < 0.65:
        k = cv2.dilate(k, np.ones(R.choice([(1, 2), (2, 1), (2, 2)]), 'u1'))  # heavy
    if m > 0.5 or R.random() < 0.4:
        f = cv2.resize(
            np.random.uniform(
                R.uniform(0.25, 0.7), 1.1, (R.randint(3, 12), R.randint(3, 8))
            ).astype('f4'),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        k = k * np.clip(f, 0.22, 1)
        if R.random() < 0.5:
            for _ in range(R.randint(1, 5)):
                x = R.randint(0, w - 4)
                k[:, x : x + R.randint(1, 3)] *= R.uniform(0.1, 0.6)  # dead head element
        if R.random() < 0.3:
            k *= np.random.random((h, w)) > R.uniform(0.02, 0.15)  # speckled ink
    return np.clip(255 - k, 0, 255)


def augment(im, segs, hard=1.0):
    a = np.asarray(im, np.float32)
    h, w = a.shape
    r = R.random
    if r() < 0.12:
        a = a.astype('u1').copy()
        cv2.putText(
            a,
            R.choice(['PAID', 'COPY', 'ORIGINAL', 'RECEIVED']),
            (R.randint(0, w // 2), R.randint(h // 3, h - 50)),
            cv2.FONT_HERSHEY_DUPLEX,
            R.uniform(1, 3),
            R.randint(130, 200),
            R.randint(2, 5),
            cv2.LINE_AA,
        )
        a = a.astype('f4')
    if r() < 0.3:
        a = printer(a)
    if r() < 0.16:
        a = 255 - (255 - a) * R.uniform(0.25, 0.7)  # faded print
    bg = R.randint(20, 255)
    pad = R.randint(0, int(0.06 * w)) if r() < 0.5 else 0
    ang = math.radians(R.gauss(0, 1.1) * hard)
    c, s = math.cos(ang), math.sin(ang)
    z = R.uniform(0.75, 1.1)
    W, Hh = int((w + 2 * pad) * z), int((h + 2 * pad) * z)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    q = (src - [w / 2, h / 2]) @ np.float32([[c, s], [-s, c]]) * z + [W / 2, Hh / 2]
    if r() < 0.4:
        q = q + np.random.uniform(-0.012, 0.012, (4, 2)) * [W, Hh] * hard
    M = cv2.getPerspectiveTransform(src, q.astype('f4'))
    a = cv2.warpPerspective(
        a, M, (W, Hh), flags=cv2.INTER_AREA if z < 0.9 else cv2.INTER_LINEAR, borderValue=bg
    )
    out = []
    for g in segs:
        x0, y0, x1, y1 = g['box']
        o = cv2.perspectiveTransform(
            np.float32([[[x0 - 2, y0 - 2], [x1 + 2, y0 - 2], [x1 + 2, y1 + 2], [x0 - 2, y1 + 2]]]),
            M,
        )[0]
        out.append(dict(text=g['text'], tags=g['tags'], quad=o.round(1).tolist()))
    if r() < 0.4:
        gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, Hh))
        a *= 1 - R.uniform(0, 0.35) * np.clip(gx * R.uniform(-1, 1) + gy * R.uniform(-1, 1), 0, 1)
    if r() < 0.45:
        a = cv2.GaussianBlur(a, (0, 0), R.uniform(0.3, 1.1))
    if r() < 0.2:
        f = R.uniform(0.55, 0.85)
        a = cv2.resize(cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (W, Hh))
    if r() < 0.6:
        a = a + np.random.normal(0, R.uniform(2, 14), a.shape)
    if r() < 0.1:
        # fax / photocopy
        a = np.where(
            a
            > np.percentile(a, 0.5)
            + (np.percentile(a, 60) - np.percentile(a, 0.5)) * R.uniform(0.45, 0.75),
            250.0,
            10.0,
        )
    if r() < 0.5:
        a = (a - 128) * R.uniform(0.7, 1.2) + 128 + R.uniform(-25, 15)
    a = np.clip(a, 0, 255).astype('u1')
    if r() < 0.5:
        a = cv2.imdecode(
            cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, R.randint(30, 90)])[1], 0
        )
    return a, out


def sample(aug=True):
    p = invoice() if R.random() < 0.62 else receipt()
    return augment(p.im, p.seg) if aug else augment(p.im, p.seg, 0)


if __name__ == '__main__':
    import sys
    import time

    R.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    np.random.seed(0)
    t = time.time()
    S = [sample() for _ in range(12)]
    print(
        's/page %.2f' % ((time.time() - t) / 12),
        'segments',
        [len(s[1]) for s in S],
        'fonts',
        len(fonts()),
    )
    H = 900
    cv2.imwrite(
        'sheet.jpg',
        np.hstack(
            [
                cv2.resize(a, (int(a.shape[1] * H / a.shape[0]), H), interpolation=cv2.INTER_AREA)
                for a, _ in S[:5]
            ]
        ),
    )
    a, g = S[0]
    b = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    for s in g:
        cv2.polylines(
            b, [np.int32(s['quad'])], True, (0, 160, 0) if max(s['tags']) == 0 else (0, 0, 255), 2
        )
    cv2.imwrite('one.jpg', b)
