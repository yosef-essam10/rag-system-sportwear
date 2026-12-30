"""Generate the synthetic source PDF used by this project.

The store in the document is fictional. The PDF is deliberately messy in the
ways real "print to PDF" exports are messy, so that the cleaning step in
``ingestion.py`` has something real to fix:

  * a repeated running header and footer on every page
  * "Page X of Y" footers plus a bare page number
  * a trailing blank page
  * runs of extra spaces and a whitespace-only line
  * a sentence broken by a hard line break in the middle
  * a hyphenated word split across two lines ("water-" / "proof")

Run:  python tools/make_corpus_pdf.py
Out:  data/stride_sportswear_store_guide.pdf
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "stride_sportswear_store_guide.pdf"

RUNNING_HEADER = "STRIDE SPORTSWEAR  -  STORE INFORMATION GUIDE"
RUNNING_FOOTER = "Stride Sportswear  |  Internal store guide  |  stride-sportswear.example"

TITLE = ParagraphStyle(
    "Title", fontName="Helvetica-Bold", fontSize=17, leading=21, spaceAfter=10
)
HEADING = ParagraphStyle(
    "Heading", fontName="Helvetica-Bold", fontSize=12, leading=15, spaceBefore=10, spaceAfter=4
)
BODY = ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=13.5, spaceAfter=6)


def draw_page_furniture(canvas, doc):
    """Repeated header, footer and page number - the noise cleaning must remove."""
    canvas.saveState()
    width, height = A4
    canvas.setFont("Helvetica-Oblique", 8)
    canvas.drawString(2.0 * cm, height - 1.4 * cm, RUNNING_HEADER)
    canvas.drawRightString(width - 2.0 * cm, height - 1.4 * cm, "Page %d of 4" % doc.page)
    canvas.drawString(2.0 * cm, 1.4 * cm, RUNNING_FOOTER)
    canvas.setFont("Helvetica", 8)
    # A bare page number on its own baseline, as many exports leave behind.
    canvas.drawCentredString(width / 2.0, 1.0 * cm, str(doc.page))
    canvas.restoreState()


def story():
    s = []
    s.append(Paragraph("Stride Sportswear - Store Information Guide", TITLE))
    s.append(
        Paragraph(
            "Internal reference for store staff and the customer service team. "
            "Last updated: March 2026. Questions about this document go to the store manager.",
            BODY,
        )
    )

    s.append(Paragraph("About the Store", HEADING))
    s.append(
        Paragraph(
            "Stride Sportswear is an independent sportswear retailer in Nasr City, Cairo. "
            "It opened in 2019, started by two former running coaches who wanted a shop where "
            "customers could be fitted properly instead of guessing a size online. The store "
            "carries around 1,200 products from 24 brands and employs 11 people, three of whom "
            "are trained gait analysts. The shop floor is 260 square metres, with a small "
            "treadmill room at the back used for gait analysis and shoe testing.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "We are not a franchise and we do not sell through marketplaces. Everything on the "
            "website is stock we hold in this store, and every order is packed here.",
            BODY,
        )
    )

    s.append(Paragraph("Location and Parking", HEADING))
    s.append(
        Paragraph(
            "The store is at 14 El-Nasr Street, off Abbas El-Akkad, Nasr City, Cairo 11765. "
            "It is on the ground floor of the El-Baraka building, next to El-Ezaby pharmacy and "
            "about 350 metres from the north gate of City Stars mall. The nearest metro stop is "
            "Stadium on line 3, a 12 minute walk.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "There is an underground car park in the same building with space for 20 cars. "
            "Parking is free for the first two hours for customers who spend more than EGP 500, "
            "and EGP 15 per hour after that. Street parking outside is metered until 8pm and is "
            "usually full on Thursday evenings.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "The entrance is step-free and the shop floor, fitting area and treadmill room are "
            "all reachable by wheelchair,<br/>although the lift to the car park is narrow and "
            "needs a staff key.",
            BODY,
        )
    )

    s.append(Paragraph("Opening Hours", HEADING))
    s.append(
        Paragraph(
            "Saturday to Thursday the store is open from 10:00 to 22:00. On Friday we open late, "
            "from 14:00 to 22:00, because of prayers. During Ramadan the hours change to 11:00 "
            "until 23:00 for the whole month. We are closed on 1 January and on the first day of "
            "Eid al-Fitr. Last entry is 30 minutes before closing.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "The gait analysis lab keeps shorter hours: 12:00 to 20:00, Saturday to Thursday "
            "only, and it is closed on public holidays. Bookings are 20 minutes long and the "
            "last slot starts at 19:30.",
            BODY,
        )
    )
    s.append(Paragraph("   ", BODY))
    s.append(PageBreak())

    s.append(Paragraph("Product Range", HEADING))
    s.append(
        Paragraph(
            "We sell road and trail running shoes, training and lifestyle apparel, football kits, "
            "basketball shoes, swimwear, kids' sportswear and gym accessories. The main brands are "
            "Nike, Adidas, Puma, Asics, Hoka, New Balance, Under Armour and Speedo.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "Typical price bands: running shoes&nbsp;&nbsp;&nbsp;&nbsp;EGP 2,800 to EGP 6,500;"
            "&nbsp;&nbsp;&nbsp;football kits&nbsp;&nbsp;&nbsp;EGP 1,200 to EGP 2,400;"
            "&nbsp;&nbsp;&nbsp;compression tops&nbsp;&nbsp;&nbsp;&nbsp;EGP 650 to EGP 1,400;"
            "&nbsp;&nbsp;&nbsp;swimwear&nbsp;&nbsp;&nbsp;&nbsp;EGP 450 to EGP 1,900. Sale stock is "
            "a separate rail at the back of the store and is marked down by 20 to 50 percent.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "Sizing runs from EU 39 to EU 48 for men, EU 35 to EU 43 for women and EU 28 to EU 38 "
            "for kids. Half sizes are stocked in running shoes only. Three running models are "
            "available in a wide fit: the Asics Gel-Kayano 31, the New Balance 860v14 and the "
            "Hoka Arahi 7.",
            BODY,
        )
    )

    s.append(Paragraph("Sizing and Fitting", HEADING))
    s.append(
        Paragraph(
            "Gait analysis is free with any shoe purchase and costs EGP 100 without one. It takes "
            "about 20 minutes: we film you running on the treadmill for two minutes, measure your "
            "arch height and look at the wear pattern on your old shoes, so bring those with you. "
            "The analyst then recommends two or three models based on your pronation and weekly "
            "mileage.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "Two things to warn customers about. Hoka and New Balance trail shoes run about half a "
            "size small, so most people go up half a size. And our running shoes are not "
            "water-<br/>proof unless the model name says GTX; the mesh uppers are breathable and "
            "will soak through in heavy rain.",
            BODY,
        )
    )
    s.append(PageBreak())

    s.append(Paragraph("Returns and Exchanges", HEADING))
    s.append(
        Paragraph(
            "Customers can return anything within 30 days of purchase with the receipt. Items "
            "must be unworn, unwashed and have the tags attached. Shoes may be tried on indoors "
            "only; if the soles are marked or dirty we cannot take them back. Swimwear, socks and "
            "items marked final sale cannot be returned at all.",
            BODY,
        )
    )
    s.append(
        Paragraph(
            "Exchanges for a different size are free and can be done in store the same day. "
            "Refunds go back to the original payment method within 5 working days. Cash refunds "
            "above EGP 3,000 are paid by bank transfer instead, because the till float is limited. "
            "Online orders can be returned in store or sent back by courier, in which case EGP 60 "
            "is deducted from the refund to cover the courier.",
            BODY,
        )
    )

    s.append(Paragraph("Delivery and Click and Collect", HEADING))
    s.append(
        Paragraph(
            "Delivery inside Cairo and Giza takes 1 to 2 working days and costs EGP 45, free on "
            "orders above EGP 1,500. Other governorates take 2 to 4 working days and cost EGP 70. "
            "Click and Collect orders are ready within 2 hours during opening hours and are held "
            "for 3 days before the order is cancelled and refunded.",
            BODY,
        )
    )

    s.append(Paragraph("Payment and Loyalty", HEADING))
    s.append(
        Paragraph(
            "We accept cash, Visa and Mastercard, Meeza cards, InstaPay, Apple Pay and Valu "
            "instalments. Valu is available on orders from EGP 1,000, split over 3 or 6 months. "
            "Stride Club members earn 1 point for every EGP 10 spent, and 500 points can be "
            "redeemed for EGP 100 off. Points are doubled in the customer's birthday month. Gift "
            "cards do not earn points and cannot be exchanged for cash.",
            BODY,
        )
    )

    s.append(Paragraph("Contact", HEADING))
    s.append(
        Paragraph(
            "Store phone: 02 2261 4477. WhatsApp: 010 9988 2211. Email: "
            "hello@stride-sportswear.example. Instagram: @stridestore. The store manager is Hana "
            "Farouk. Complaints sent by email are answered within 2 working days; complaints about "
            "a fitting should be marked for the manager's attention.",
            BODY,
        )
    )

    s.append(Spacer(1, 10))
    s.append(Paragraph("End of store information guide.", BODY))
    # A trailing page break with nothing after it: the blank fourth page that
    # most "print to PDF" exports leave behind.
    s.append(PageBreak())
    s.append(Spacer(1, 1))
    return s


def build():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUT_PATH),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.2 * cm,
        bottomMargin=2.2 * cm,
        title="Stride Sportswear - Store Information Guide",
        author="Stride Sportswear",
        subject="Fictional store information guide (synthetic corpus for a RAG demo)",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal", showBoundary=0)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=draw_page_furniture)])
    doc.build(story())
    print("Wrote %s (%d bytes)" % (OUT_PATH, OUT_PATH.stat().st_size))


if __name__ == "__main__":
    build()
