"""Colour palette shared by every figure script.

The colours follow Okabe and Ito's palette, which readers with the common forms of colour-vision deficiency can
tell apart; line styles and markers stay distinct as well, so every figure also reads when printed in grey.
"""

BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
# further colours for the extended figures that draw every system
WINE = "#882255"
DARKGREEN = "#117733"
TEAL = "#44AA99"
INDIGO = "#332288"
BROWN = "#8C510A"
GREY = "#7F7F7F"
LIGHTGREY = "#D9D9D9"
GRID = "#E5E5E5"

# one colour per system, used in every line figure
SYSTEM = {
    "Newcomer-only head": BLACK,
    "Certified joint head": VERMILLION,
    "Matched control": BLUE,
    "SNI-CIDS + local channels": GREEN,
    "SNI-CIDS as published": PURPLE,
    "Native fusion": ORANGE,
    "Sign-constrained joint head": SKY,
    "Local tree only": BROWN,
    "Pooled fine-tuning": WINE,
    "Probe flip": DARKGREEN,
    "HTL, all channels": TEAL,
    "DANN fine-tuned": INDIGO,
    "FedAvg + personal head": GREY,
    "Isolation Forest": ORANGE,
    "SUMMA": BLUE,
    "Pooled": GREEN,
}

# corpora (newcomers) in the scatter figures
CORPUS = {"UNSW": BLUE, "BOT": VERMILLION, "TON": GREEN, "C18": PURPLE, "NSL": ORANGE}

# tiers
TIER = {"R": BLUE, "Rnf": VERMILLION, "H": GREEN, "Rs": PURPLE}


def light(hex_colour, amount=0.75):
    """The colour mixed with white (amount = share of white), for bands and fills."""
    h = hex_colour.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    mix = [round(c + (255 - c) * amount) for c in rgb]
    return "#{:02X}{:02X}{:02X}".format(*mix)
