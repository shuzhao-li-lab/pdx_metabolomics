"""Lipid class, sum composition and sub-structure from compound names.
Handles the usual notation (Cer(d18:1/24:0), Cer[NS] d34:1, PC 32:2, LysoPC(15:0/0:0), TAG(50:1), PG 44:12) AND systematic / IUPAC-style names (1-palmitoyl-2-hydroxy-sn-glycero-3-phosphoethanolamine,
N-[1,3-dihydroxyoctadec-4-en-2-yl]hexadecanamide, (2-aminoethoxy)[...]phosphinic acid ether PEs, acylcarnitines by acyl name, free fatty acids).
parse_lipid_full(name) -> dict(cls, C, DB, base, acylC, ether) or None;  parse_lipid(name) -> (cls, C, DB) for older code."""
import re
import numpy as np

TOK = re.compile(r"(?:[dtO]-|P-|d|t)?(\d+):(\d+)")
STEMS = {"meth": 1, "eth": 2, "prop": 3, "but": 4, "pent": 5, "hex": 6, "hept": 7, "oct": 8, "non": 9, "dec": 10, "undec": 11, "dodec": 12, "tridec": 13, "tetradec": 14, "pentadec": 15, "hexadec": 16,
         "heptadec": 17, "octadec": 18, "nonadec": 19, "eicos": 20, "icos": 20, "heneicos": 21, "docos": 22, "tricos": 23, "tetracos": 24, "pentacos": 25, "hexacos": 26}
UNS = {"": 0, "en": 1, "dien": 2, "trien": 3, "tetraen": 4, "pentaen": 5, "hexaen": 6}
COMMON = {"acetyl": (2, 0), "propionyl": (3, 0), "butyryl": (4, 0), "isovaleryl": (5, 0), "hydroxyisovaleryl": (5, 0), "valeryl": (5, 0), "caproyl": (6, 0), "capryloyl": (8, 0), "capryl": (8, 0), "caprinoyl": (10, 0),
          "lauroyl": (12, 0), "myristoyl": (14, 0), "palmitoyl": (16, 0), "palmitoleoyl": (16, 1), "stearoyl": (18, 0), "oleoyl": (18, 1), "linoleoyl": (18, 2), "linolenoyl": (18, 3), "arachidyl": (20, 0), "arachidoyl": (20, 0),
          "arachidonoyl": (20, 4), "behenoyl": (22, 0), "lignoceroyl": (24, 0), "caproic": (6, 0), "caprylic": (8, 0), "capric": (10, 0), "lauric": (12, 0), "myristic": (14, 0), "palmitic": (16, 0), "stearic": (18, 0),
          "oleic": (18, 1), "linoleic": (18, 2), "arachidonic": (20, 4)}
_STEM_RE = "|".join(sorted(STEMS, key=len, reverse=True))
ACYL = re.compile(rf"(?P<stem>{_STEM_RE})(?:a)?(?:-?[\d.,EZRS()-]*-)?(?P<un>(?:di|tri|tetra|penta|hexa)?en|an)(?:oyl|oic|oate|oyloxy|yloxy|amide|yl)?", re.I)
KW = re.compile(r"(?i)" + "|".join(sorted(COMMON, key=len, reverse=True)))


def acyl(text):
    """(carbons, double bonds) of the first acyl chain named in text, or None."""
    t = text.lower(); m = KW.search(t)
    if m: return COMMON[m.group(0).lower()]
    m = ACYL.search(t)
    if m:
        un = m.group("un").lower(); return STEMS[m.group("stem").lower()], (0 if un == "an" else UNS.get(un, 0))
    return None


def _full(cls, C=np.nan, DB=np.nan, base=None, acylC=np.nan, ether=False):
    return dict(cls=cls, C=C, DB=DB, base=base, acylC=acylC, ether=ether)


def parse_lipid_full(name):
    if not isinstance(name, str): return None
    n = name.strip(); nl = n.lower()
    # ---- ceramides and hexosylceramides in lipid notation
    if re.match(r"^(GlcCer|HexCer|Hex1Cer|GalCer)", n):
        t = TOK.findall(n); return _full("HexCer", sum(int(a) for a, b in t) if t else np.nan, sum(int(b) for a, b in t) if t else np.nan)
    if re.match(r"^(Cer|Ceramide|\d+:\d+\(2S-OH\)\s*Ceramide|C\d+\s*Dihydroceramide)", n):
        t = TOK.findall(n)
        if not t: return _full("Cer")
        if not re.search(r"(?:^|[\s(\[/])[dt]\d+:\d+", n): return _full("Cer")                       # no sphingoid base given: sum composition undefined
        base = None; m = re.search(r"([dt])(\d+):(\d+)", n)
        if m:
            if "/" in n[m.start():] or n[m.start() - 1:m.start()] in "(": base = f"{m.group(1)}{m.group(2)}:{m.group(3)}"
        if base is None:                                                                           # Cer[NS] d34:1 -> sphingosine; Cer[NDS] -> dihydro; Cer[NP] -> phyto
            if re.search(r"\[NDS\]|\[ADS\]", n): base = "d18:0"
            elif re.search(r"\[NS\]|\[AS\]", n): base = "d18:1"
            elif re.search(r"\[NP\]|\[AP\]", n): base = "t18:0"
        C = sum(int(a) for a, b in t); DB = sum(int(b) for a, b in t); bc = int(base[1:3]) if base else np.nan
        return _full("Cer", C, DB, base, (C - bc) if base else np.nan)
    # ---- ceramide, IUPAC style: N-[(4E)-1,3-dihydroxyoctadec-4-en-2-yl]hexadecanamide
    m = re.search(r"N-\[.*?dihydroxy(?P<b>[a-z]+?)(?:a)?-?[\d.,EZ-]*-?(?P<u>dien|en|an)[^\]]*-2-yl\](?P<a>[a-z]+?)amide", nl)
    if m and m.group("b") in STEMS:
        bC, bDB = STEMS[m.group("b")], {"an": 0, "en": 1, "dien": 2}[m.group("u")]; a = acyl(m.group("a") + "oyl"); aC, aDB = a if a else (np.nan, np.nan)
        return _full("Cer", bC + aC, bDB + aDB, f"d{bC}:{bDB}", aC)
    if nl.startswith("dihydroceramide"): return _full("Cer", base="d18:0")
    # ---- lysophospholipids in lipid notation (LysoPC, LysoPE, LysoPI, LysoPA, LysoPS, LysoPG, LPC ...)
    m = re.match(r"^(?:Lyso|L)(P[CEIASG])\b", n)
    if m:
        t = TOK.findall(n); return _full("L" + m.group(1), sum(int(a) for a, b in t) if t else np.nan, sum(int(b) for a, b in t) if t else np.nan, ether="O-" in n or "P-" in n)
    if re.match(r"^PC\(\d+:\d+/0:0\)", n): t = TOK.findall(n); return _full("LPC", sum(int(a) for a, b in t), sum(int(b) for a, b in t))
    # ---- lysophospholipids, systematic names
    m = re.search(r"glycero-?3?-?(phosphoethanolamine|phosphocholine|phosphoserine|phosphoinositol|phosphoglycerol|phosphate)|glycerophospho(ethanolamine|choline|serine|inositol|glycerol)|glycero-3-(PC|PE)\b", nl)
    if m and re.search(r"^(1-|2-)?[a-z0-9]", nl) and acyl(nl.split("glycero")[0]):
        head = m.group(0); cls = ("LPE" if "ethanolamine" in head or head.endswith("pe") else "LPC" if "choline" in head or head.endswith("pc") else "LPS" if "serine" in head else "LPI" if "inositol" in head else "LPG" if "glycerol" in head else "LPA")
        a = acyl(nl.split("glycero")[0]); return _full(cls, a[0], a[1])
    if "pentahydroxycyclohexyl" in nl and re.search(r"octadecanoate|hexadecanoate|oleate|arachidon", nl):
        a = acyl(nl.split("]")[-1]) or acyl(nl); return _full("LPI", *(a if a else (np.nan, np.nan)))
    # ---- phosphatidylethanolamine, IUPAC style (plasmalogens / ethers carry a "yloxy" chain with a 1-en)
    if "(2-aminoethoxy)" in nl and "phosphinic acid" in nl:
        ch = re.findall(r"\[([a-z0-9.,\-]+?)(?:oyloxy|yloxy)\]", nl); parts = [acyl(c + "oyl") for c in ch]; parts = [p for p in parts if p]
        if len(parts) >= 2: return _full("PE", sum(p[0] for p in parts), sum(p[1] for p in parts), ether=("en-1-yloxy" in nl or "-1-yloxy" in nl))
    # ---- acylcarnitines
    if "carnitine" in nl:
        a = acyl(nl.split("carnitine")[0].strip(" -")); return _full("Acylcarnitine", a[0] if a else np.nan, a[1] if a else np.nan, acylC=a[0] if a else np.nan)
    # ---- usual notation: phospholipids and glycerolipids
    for cls, pat in (("SM", r"^(SM|Sphingomyelin)\b"), ("LPC", r"^(LysoPC|LPC)"), ("LPE", r"^(LysoPE|LPE)"), ("PC", r"^PC\b"), ("PE", r"^PE\b"), ("PG", r"^PG\b"), ("PI", r"^PI\b"), ("PS", r"^PS\b"),
                     ("TAG", r"^(TAG|TG)\b"), ("DAG", r"^(DG|DAG)\b")):
        if re.search(pat, n):
            t = TOK.findall(n); return _full(cls, sum(int(a) for a, b in t) if t else np.nan, sum(int(b) for a, b in t) if t else np.nan, ether=bool(re.search(r"\(?(O|P)-\d+:\d+", n)))
    # ---- triacylglycerols by name
    m = re.match(r"^glyce(?:ryl|rol) tri([a-z]+?)(?:ate|ine)$", nl)
    if m:
        a = acyl(m.group(1) + "oyl") or ((18, 1) if "ole" in m.group(1) else None)
        if a: return _full("TAG", 3 * a[0], 3 * a[1])
    # ---- free fatty acids
    if re.search(r"(?:oic|ic) acid$", nl) and not re.search(r"benz|amino|ammonio|phos|nonulos|methylbutane|carbox|phenyl|nicotin|perfluoro|fluoro|chloro|sulf", nl):
        a = acyl(nl.replace("hydroxy", "").replace("oxo", ""))
        if a: return _full("FA", a[0], a[1], ether=False)
    return None


def parse_lipid(name):
    r = parse_lipid_full(name); return None if r is None else (r["cls"], r["C"], r["DB"])


CLASS_ORDER = ["Cer", "HexCer", "SM", "LPC", "LPE", "LPI", "LPS", "LPA", "LPG", "PC", "PE", "PG", "PI", "PS", "TAG", "DAG", "Acylcarnitine", "FA"]
EXOGENOUS_LIPID = re.compile(r"(?i)tributyr|tripropan|trihexanoate|tridodecanoate|glyceryl trioleate")
