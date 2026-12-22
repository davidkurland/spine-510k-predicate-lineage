"""Canonical company, brand-family and product-code maps for spine device work.

Corporate parents are as of September 2026. Keep the PARENT order (first regex match wins) when adding rules.
"""
import re

# (regex on upper-cased manufacturer or applicant name, current parent, legacy unit)
PARENT = [
    (r"NU ?VASIVE", "Globus Medical", "NuVasive legacy"),
    (r"GLOBUS", "Globus Medical", "Globus legacy"),
    (r"MEDICREA", "Medtronic", "Medicrea"),
    (r"TITAN SPINE|TITAN MANUFACTURING", "Medtronic", "Titan Spine"),
    (r"MAZOR", "Medtronic", "Mazor"),
    (r"KYPHON", "Medtronic", "Kyphon"),
    (r"MEDTRONIC|\bMDT\b|SOFAMOR|WARSAW ORTHO|DANEK|\bMSD\b", "Medtronic", "Medtronic core"),
    (r"ALPHATEC|SAFEOP", "Alphatec", "Alphatec"),
    (r"SYNTHES|MEDOS|DEPUY|ACROMED|OBERDORF|WRIGHTS LANE|\bEIT\b|EMERGING IMPLANT", "DePuy Synthes", "DePuy Synthes"),
    # Stryker sold its US spinal implants business to VB Spine on 2025-04-01; K2M-legacy implants are listed there.
    (r"VB SPINE|VISCOGLIOSI", "VB Spine", "VB Spine (ex-Stryker spine implants)"),
    (r"K2M", "VB Spine", "K2M legacy"),
    (r"MAKO|STRYKER|HOWMEDICA|VERTOS|ORTHOVITA", "Stryker", "Stryker"),
    # Medtech SA (ROSA) only; CG MedTech (Korean spine OEM) is matched separately below.
    (r"^MEDTECH\b|MEDTECH S\.?A\.?S?\b|ORTHOSOFT", "Zimmer Biomet", "ROSA"),
    (r"HIGHRIDGE|ZIMVIE|ZIMMER|BIOMET|\bEBI\b|INTERPORE|LANX|\bLDR\b|ABBOTT SPINE|SPINAL CONCEPTS|ENDIUS|PARADIGM SPINE", "Highridge (ex-Zimmer Spine)", "Highridge (ex-Zimmer Spine)"),
    (r"ORTHOFIX|SEASPINE|BLACKSTONE|SPINAL KINETICS|7D SURGICAL|ISOTIS", "Orthofix", "Orthofix"),
    (r"AESCULAP|B\. ?BRAUN", "B. Braun Aesculap", "B. Braun Aesculap"),
    (r"BRAINLAB", "Brainlab", "Brainlab"),
    (r"AUGMEDICS", "Augmedics", "Augmedics"),
    (r"LIFE SPINE", "Life Spine", "Life Spine"), (r"SPINE WAVE", "Spine Wave", "Spine Wave"),
    (r"SPINEOLOGY", "Spineology", "Spineology"), (r"SPINEART", "Spineart", "Spineart"),
    (r"SPINAL ELEMENTS|AMENDIA", "Spinal Elements", "Spinal Elements"), (r"CORELINK", "Zavation", "CoreLink (Zavation since 2023-06)"),
    (r"X-SPINE|XTANT|RTI SURG|PIONEER SURG|SURGALIGN", "Xtant / RTI / Surgalign", "Xtant / RTI / Surgalign"),
    (r"L&K|L & K", "L&K Biomed", "L&K Biomed"), (r"ECENTIAL", "eCential Robotics", "eCential Robotics"),
    (r"S\.?M\.?A\.?I\.?O", "SMAIO", "SMAIO"), (r"CARLSMED", "Carlsmed", "Carlsmed"),
    (r"CENTINEL", "Centinel Spine", "Centinel Spine"), (r"MEDACTA", "Medacta", "Medacta"),
    (r"ULRICH", "Ulrich", "Ulrich"), (r"ORTHOPEDIATRICS", "OrthoPediatrics", "OrthoPediatrics"),
    (r"CG ?MEDTECH", "CG MedTech", "CG MedTech"),  # Korean spine OEM
    # Top GUDID spine labelers; parent = owner of the spine business (public company and trade sources).
    (r"GBS\s*COMMONWEALTH", "GBS Commonwealth", "GBS Commonwealth"),
    (r"ASTURA\s*MEDICAL", "Astura Medical", "Astura Medical"),
    (r"DIO\s*MEDICAL", "Dio Medical", "Dio Medical"),
    (r"CHOICE\s*SPINE", "Zavation", "ChoiceSpine"),
    (r"GENESYS\s*(ORTHOPEDICS|SPINE)", "Genesys Spine", "Genesys Spine"),
    (r"CORENTEC", "Corentec", "Corentec"),
    (r"SIGNUS", "SIGNUS Medizintechnik", "SIGNUS Medizintechnik"),
    (r"X[EÊ]NIX\s*MEDICAL", "Xenix Medical", "Xenix Medical"),
    (r"NEXUS\s*SPINE", "Nexus Spine", "Nexus Spine"),
    (r"KALITEC", "Kalitec Medical", "Kalitec Medical"),
    (r"CURITEVA", "Curiteva", "Curiteva"),
    (r"INTEGRITY\s*IMPLANTS", "Accelus", "Integrity Implants"),
    (r"VY\s*SPINE", "VySpine", "VySpine"),
    (r"ICOTEC", "icotec", "icotec"),
    (r"SINTEA\s*PLUSTEK", "Sintea Plustek", "Sintea Plustek"),
    (r"ACUITY\s*SURGICAL", "Acuity Surgical", "Acuity Surgical"),
    (r"NVISION\s*BIOMEDICAL", "NVision Biomedical Technologies", "NVision Biomedical Technologies"),
    (r"NANOVIS", "Nanovis", "Nanovis"),
    (r"XENCO\s*MEDICAL", "Xenco Medical", "Xenco Medical"),
    (r"\bZAVATION\b", "Zavation", "Zavation"),
    (r"\bNEXXT\s*SPINE\b", "Nexxt Spine", "Nexxt Spine"),
    (r"\bPRECISION\s*SPINE\b", "Precision Spine", "Precision Spine"),
    (r"\bNEXT\s*ORTHOSURGICAL\b", "Nipro", "Next Orthosurgical (closed 2026-02)"),
    (r"\bCAPTIVA\s*SPINE\b", "Exactech", "Captiva Spine"),
    (r"\bCLARIANCE\b", "Clariance SpineVision", "Clariance"),
    (r"\bSILONY\b", "Silony Medical (Silony Spine)", "Silony Medical (Silony Spine)"),
    (r"\bEVOLUTION\s*SPINE\b", "Evolution Spine", "Evolution Spine"),
    (r"\bPANTHEON\s*SPINAL\b", "Pantheon Spinal", "Pantheon Spinal"),
    (r"\bSPINEVISION\b", "Clariance SpineVision", "SpineVision"),
    (r"\b4\s*WEB\s*MEDICAL\b", "4WEB Medical", "4WEB Medical"),
    (r"\bFLOSPINE\b", "FloSpine", "FloSpine"),
    (r"\bMET\s*1\s*TECHNOLOGIES\b", "MET 1 Technologies", "MET 1 Technologies"),
    (r"\bCARBOFIX\b", "CarboFix Orthopedics", "CarboFix Orthopedics"),
    (r"\bZSFAB\b", "ZSFab", "ZSFab"),
    (r"\bNEUROSTRUCTURES\b", "NeuroStructures (NuGen Surgical)", "NeuroStructures (NuGen Surgical)"),
    (r"\bSPINEWAY\b", "Spineway", "Spineway"),
    (r"\bSPINEUP\b", "SpineUp", "SpineUp"),
    (r"SPINECRAFT", "SpineCraft", "SpineCraft"),
    (r"GS\s*MEDICAL", "GS Medical", "GS Medical"),
    (r"ALPHA\s*AI\b|ALPHANOX", "Alpha AI (ex-Solco Biomedical)", "Alpha AI Korea"),
    (r"BK\s*MEDITECH", "BK Meditech", "BK Meditech"),
    (r"CTL\s*MEDICAL", "CTL Medical", "CTL Medical"),
    (r"SOLCO\s*BIOMEDICAL", "Alpha AI (ex-Solco Biomedical)", "Solco India"),
    (r"SPINEFRONTIER", "SpineFrontier", "SpineFrontier"),
    (r"AURORA\s*SPINE", "Aurora Spine", "Aurora Spine"),
    (r"CUTTING\s*EDGE\s*SPINE", "Cutting Edge Spine", "Cutting Edge Spine"),
    (r"KYOCERA\s*MEDICAL", "Kyocera", "Kyocera Medical Technologies"),
    (r"INTEGRA\s*LIFESCIENCES", "Integra LifeSciences", "Integra LifeSciences"),
    (r"OMNIA\s*MEDICAL", "Omnia Medical", "Omnia Medical"),
    (r"VALORUS\s*SPINE", "Valorus Spine", "Valorus Spine"),
    (r"REPUBLIC\s*SPINE", "Republic Spine", "Republic Spine"),
    (r"BAAT\s*MEDICAL", "BAAT Medical", "BAAT Medical"),
    (r"EMINENT\s*SPINE", "Eminent Spine", "Eminent Spine"),
    (r"COLIGNE", "coLigne", "coLigne"),
    (r"\bIMPLANET\b", "Implanet (Sanyou Medical)", "Implanet"),
    (r"WILTROM", "Wiltrom", "Wiltrom"),
    (r"MEDYSSEY", "Medyssey", "Medyssey"),
    (r"DEGEN\s*MEDICAL", "DeGen Medical", "DeGen Medical"),
    (r"^SUMMIT SPINE LLC$", "Summit Spine", "Summit Spine (owner unverified)"),
    (r"ALTUS SPINE", "Altus Spine", "Altus Spine"),
    (r"MEDITECH SPINE", "Spineart", "Meditech Spine"),
    (r"CAMBER SPINE", "Camber Spine Technologies", "Camber Spine Technologies"),
    (r"SINTX", "SINTX Technologies", "SINTX Technologies"),
    (r"^INNO HOLDINGS", "INNO Holdings", "INNO Holdings (owner unverified)"),
    (r"TYBER MEDICAL", "Tyber Medical (Montagu)", "Tyber Medical"),
    (r"JEIL MEDICAL", "Jeil Medical", "Jeil Medical"),
    (r"ORTHO DEVELOPMENT", "Ortho Development (Japan MDM)", "Ortho Development"),
    (r"SIGNATURE ORTHOPAEDICS", "Signature Orthopaedics", "Signature Orthopaedics"),
    (r"OSSEUS", "Osseus Fusion Systems", "Osseus Fusion Systems"),
    (r"BIEDERMANN MOTECH", "Biedermann Motech", "Biedermann Motech"),
    (r"ATLAS SPINE", "Atlas Spine", "Atlas Spine"),
    (r"SHANDONG WEIGAO ORTHOPAEDIC|WEIGAO ORTHOPAEDIC", "Weigao", "Weigao Orthopaedic"),
    (r"INTELIVATION", "Intelivation Technologies", "Intelivation Technologies"),
    (r"BACK\s*2\s*BASICS?\s*DIRECT", "WishBone Medical", "Back 2 Basics"),
    # Open Payments payers
    (r"RELIEVANT", "Boston Scientific", "Relievant (Boston Scientific since 2023-11-17)"),
    (r"VERTIFLEX", "Boston Scientific", "Vertiflex (Boston Scientific since 2019-06-11)"),
    (r"BOSTON SCIENTIFIC", "Boston Scientific", "Boston Scientific"),
    (r"SI[-\s]?BONE", "SI-BONE", "SI-BONE"),
    (r"PROVIDENCE\s+MEDICAL\s+TECH", "Providence Medical Technology", "Providence Medical Technology"),
    (r"KUROS", "Kuros Biosciences", "Kuros Biosciences"),
    (r"PREMIA\s+SPINE", "Premia Spine", "Premia Spine"),
]

def parent(name):
    """Return (current parent, legacy unit) for a manufacturer or applicant string; ('Other', cleaned name) if unmapped."""
    u = (name or "").upper()
    for rx, p, unit in PARENT:
        if re.search(rx, u):
            return p, unit
    clean = re.sub(r"[,.]| INC$| LLC$| CORP(ORATION)?$| CO$| LTD$| SA$| AG$| GMBH$", "", u).strip().title()
    return "Other", clean or "Unknown"

FAM = [  # ordered; first match wins; applied to normalised brand, then generic name
    # Globus legacy
    (r"\bCREO\b", "CREO"), (r"RESONATE", "RESONATE"), (r"\bREVERE\b", "REVERE"), (r"\bREVOLVE\b", "REVOLVE"),
    (r"\bRISE\b|RISE-L", "RISE"), (r"SECURE[- ]?C", "SECURE-C"), (r"FORTIFY", "FORTIFY"), (r"\bXTEND\b", "XTEND"),
    (r"REFLECT", "REFLECT"), (r"\bSABLE\b", "SABLE"), (r"INDEPENDENCE", "INDEPENDENCE"), (r"COALITION", "COALITION"),
    (r"TRANSITION", "TRANSITION"), (r"ALTERA", "ALTERA"), (r"CALIBER", "CALIBER"), (r"\bXPAND\b", "XPAND"),
    (r"\bELSA\b", "ELSA"), (r"HEDRON", "HEDRON"), (r"PROVIDENCE", "PROVIDENCE"), (r"MONUMENT", "MONUMENT"),
    (r"CANOPY", "CANOPY"), (r"PROTEX", "PROTEX"), (r"EXCELSIUS", "ExcelsiusGPS"),
    # NuVasive legacy
    (r"\bRELINE", "RELINE"), (r"SIMPLIFY", "SIMPLIFY"), (r"COROENT", "CoRoent"), (r"MODULUS", "Modulus"),
    (r"PRECEPT", "Precept"), (r"X-?CORE", "X-CORE"), (r"COHERE", "Cohere"), (r"\bHELIX", "Helix"),
    (r"BRIGADE", "Brigade"), (r"ARCHON", "Archon"), (r"\bPULSE\b", "Pulse"), (r"\bTLX\b", "TLX"), (r"\bMLX\b", "MLX"),
    (r"VUEPOINT", "VuePoint"), (r"ARMADA", "Armada"), (r"SPHERX", "SpheRx"), (r"NUVASIVE ACP|\bACP\b", "NuVasive ACP"),
    # Alphatec
    (r"N?VICTUS", "Invictus"), (r"IN[IS]{1,2}GNIA", "Insignia"), (r"IDENTITI", "IdentiTi"), (r"CALIBRATE", "Calibrate"),
    (r"ARSENAL", "Arsenal"), (r"TRESTLE", "Trestle"), (r"OSSEOSCREW", "OsseoScrew"), (r"BATTALION", "Battalion"),
    (r"ILLICO", "Illico"), (r"ZODIAC", "Zodiac"), (r"TRANSCEND", "Transcend"), (r"VALENCE", "Valence"),
    (r"KODIAK", "Kodiak"), (r"\bPSX\b", "Calibrate"),
    # Medtronic
    (r"C[DH] ?HORIZON|SOLERA|VOYAGER|LONGITUDE|SEXTANT|LEGACY SPINAL", "CD Horizon"), (r"CATALYFT", "Catalyft"),
    (r"T2 ?STRATOSPHERE|\bT2\b", "T2 Stratosphere"), (r"ELEVATE", "Elevate"), (r"PIVOX", "Pivox"),
    (r"VERTEX", "Vertex"), (r"INFINITY", "Infinity OCT"), (r"ANTERALIGN", "Anteralign"), (r"\bZEVO\b", "Zevo"),
    (r"DIVERGENCE", "Divergence"), (r"ATLANTIS", "Atlantis"), (r"CAPSTONE", "Capstone"), (r"PRESTIGE", "Prestige"),
    (r"CLYDESDALE", "Clydesdale"), (r"ARTIC-?L", "Artic-L"), (r"CENTERPIECE", "Centerpiece"), (r"\bTSRH\b", "TSRH"),
    (r"VENTURE", "Venture"), (r"CRESCENT", "Crescent"), (r"PERIMETER", "Perimeter"), (r"ADAPTIX", "Adaptix"),
    (r"MODULEX", "Modulex"), (r"\bUNID\b", "UNiD (Medicrea)"), (r"PASS ?LP|\bPASS\b", "PASS (Medicrea)"),
    (r"ENDOSKELETON", "Endoskeleton (Titan)"), (r"BRYAN", "Bryan"), (r"MAZOR|RENAISSANCE", "Mazor"),
    (r"STEALTH|\bS[78]\b|\bI7\b|MEDTRONIC NAVIGATION|CART 97", "StealthStation"), (r"NAVLOCK", "NavLock instruments"),
    # DePuy Synthes
    (r"EXPEDIUM|\b5\.5 EXP|\bEXP TI|\bVERSE\b", "Expedium"), (r"VIPER", "Viper"), (r"SYMPHONY", "Symphony"),
    (r"MOUNTAINEER", "Mountaineer"), (r"T-?PAL", "T-PAL"), (r"CONCORDE", "Concorde"), (r"ZERO-?P", "Zero-P"),
    (r"SYNFIX", "SynFix"), (r"\bACIS\b", "ACIS"), (r"CONDUIT", "Conduit (EIT)"), (r"MATRIX", "Matrix"),
    (r"\bUSS\b|UNIVERSAL SPINE", "USS"), (r"PROTI", "Proti 360"), (r"PRODISC", "prodisc"), (r"VELYS", "VELYS"),
    (r"\bOPAL\b", "Opal"), (r"TELIGEN", "Teligen"), (r"\bSYNEX", "Synex"),
    # Stryker
    (r"\bXIA\b", "Xia"), (r"\bMESA\b", "Mesa"), (r"EVEREST", "Everest"), (r"SERENGETI", "Serengeti"),
    (r"\bES2\b", "ES2"), (r"MANTIS", "Mantis"), (r"AVIATOR", "Aviator"), (r"ANCHOR[- ]?C", "Anchor-C"),
    (r"CASCADIA", "Cascadia"), (r"ALEUTIAN", "Aleutian"), (r"YUKON", "Yukon"), (r"OZARK", "Ozark"),
    (r"CAYMAN", "Cayman"), (r"TRITANIUM", "Tritanium"), (r"CAPRI", "Capri"), (r"SPINEMAP|Q GUIDANCE|SPINE GUIDANCE", "Stryker navigation"),
    # Highridge / Zimmer
    (r"MOBI-?C", "Mobi-C"), (r"ROI-[CA]", "ROI"), (r"SEQUOIA", "Sequoia"), (r"INSTINCT", "Instinct"),
    (r"VITAL", "Vitality"), (r"TETHER", "The Tether"), (r"TRINICA", "Trinica"), (r"ZYSTON", "Zyston"),
    (r"POLARIS", "Polaris"), (r"AVENUE", "Avenue"), (r"ROSA", "ROSA"),
    # Orthofix
    (r"MARINER", "Mariner"), (r"SHORELINE", "Shoreline"), (r"ADMIRAL", "Admiral"), (r"MALIBU", "Malibu"),
    (r"CETRA", "Cetra"), (r"FIREBIRD", "Firebird"), (r"\bM6", "M6 (Spinal Kinetics)"), (r"7D|FLASH", "7D"),
    (r"CORAL", "Coral"),
    # others
    (r"XVISION", "xvision"), (r"CIRQ|\bCURVE (NAVIGATION|SYSTEM|IMAGE)|SPINE & TRAUMA|BRAINLAB", "Brainlab")  # CURVE only with NAVIGATION, SYSTEM or IMAGE
]
BLACK = set("UNKNOWN UNK SEE H10 N/A NA NONE UNID PATIENT THORACOLUMBAR THORACOLUMBOSACRAL SPINAL SPINE SYSTEM POLYAXIAL PEDICLE SCREW SCREWS SET SETSCREW ROD RODS CAGE IMPLANT PLATE PLATES ANTERIOR POSTERIOR CERVICAL LUMBAR TI TITANIUM APPLIANCE FIXATION ORTHOSIS INTERBODY EXPANDABLE SELF-STARTING SELF-TAPPING SINGLE-INNER MIS CANNULATED CLOSURE TOP BLOCKER PLUG STANDARD FIXED STRAIGHT DEFORMITY MONO/POLYAXIAL SCREW/ROD CAGE/SPACER LOCKING/SET SPACER VERTEBRAL BODY".split())

STRIP = r"\b(GLOBUS|NUVASIVE|MEDTRONIC|ALPHATEC|ATEC|SEASPINE|DEPUY|SYNTHES|STRYKER|K2M|ZIMMER|BIOMET|ORTHOFIX|THE|MEDICAL)\b"

def norm(s): return " ".join(re.sub(r"[^A-Z0-9 \-/\.&]", " ", re.sub(r"[®™¿´`]", "", (s or "").upper())).split())
def family(brand, generic):
    b = re.sub(STRIP, " ", norm(brand)); g = norm(generic)
    for src in (b, g):
        for rx, f in FAM:
            if re.search(rx, src): return f
    toks = [t for t in b.split() if t not in BLACK and not re.match(r"^[\d\.\-/X]+(MM)?$", t) and len(t) > 2]
    return toks[0].title() if toks else "Unspecified"


INSTR = r"INSERTER|DRIVER|SCREWDRIVER|\bTRIAL|HANDLE|REDUCER|\bTAP\b|\bAWL|PROBE|RETRACTOR|INSTRUMENT|COUNTER ?TORQUE|BENDER|CUTTER|DISTRACTOR|HOLDER|\bTOWER|EXTENDER|ROCKER|PERSUADER|WRENCH|IMPACTOR|DILATOR|\bRASP|CURETTE|RONGEUR|TAMP\b|K-?WIRE|GUIDE ?WIRE|\bDRILL|FORCEPS|\bSHAFT|FEELER|ARRAY|CLAMP|TRACKER|\bPIN\b|SLEEVE"

# FDA product-code groups
GROUPS = {
    "Posterior fixation": ["NKB", "MNI", "MNH", "MCV", "OSH", "KWP", "NQP", "JDN", "MRW", "PWG", "NQW"],
    "Anterior plates": ["KWQ"],
    "Lumbar and thoracic interbody": ["MAX", "OVD", "PHM", "OQB"],
    "Cervical interbody": ["ODP", "OVE"],
    "Vertebral body replacement": ["MQP", "PLR"],
    "Disc arthroplasty": ["MJO"],
    "Tethers": ["QHP"],
    "Robotics and navigation": ["OLO", "HAW"],
}
CODE2GROUP = {c: g for g, cs in GROUPS.items() for c in cs}
IMPLANT_CODES = [c for g, cs in GROUPS.items() if g != "Robotics and navigation" for c in cs]
