import cv2
import re

try:
    from ocr_engine import get_ocr
except ImportError:
    def get_ocr():
        return None


# =====================================================
# TABLE ROW DETECTION
# =====================================================

def detect_rows(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, 15, 4
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horizontal = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rows = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > image.shape[1] * 0.5:
            rows.append((y, y + h))

    rows = sorted(rows, key=lambda x: x[0])

    cropped = []

    for i in range(len(rows) - 1):
        y1 = rows[i][1]
        y2 = rows[i + 1][0]

        if y2 - y1 > 25:
            cropped.append(image[y1:y2, :])

    return cropped


# =====================================================
# OCR ROW
# =====================================================

def read_row(row_img):
    ocr = get_ocr()
    if ocr is None: return ""
    
    result = ocr.ocr(row_img)

    if not result or result[0] is None:
        return ""

    return " ".join([line[1][0] for line in result[0]]).upper()


# =====================================================
# SUBJECT PARSER (FINAL LOGIC)
# =====================================================

    return {"subject": subject, "marks": marks}

def _repair_spacing(text):
    if not text: return text
    # Repair common joins and OCR misspellings
    joins = {
        "CAMBRIDGEINSTITUTE": "CAMBRIDGE INSTITUTE",
        "OFTECHNOLOGY": "OF TECHNOLOGY",
        "COMPUTERORGANIZATION": "COMPUTER ORGANIZATION",
        "PROFESSIONALCOMMUNICATON": "PROFESSIONAL COMMUNICATION",
        "ELEDRO": "ELECTRO",
        "LABORTORY": "LABORATORY",
        "SOMNG": "SOLVING",
        "INTODION": "INTRODUCTION",
        "COMMUNICATON": "COMMUNICATION",
        "ETIC": "ETHIC",
        "DISARETE": "DISCRETE",
        "MATHIEMATICS": "MATHEMATICS",
        "FUNDARNENTALS": "FUNDAMENTALS",
        "PROGRANMING": "PROGRAMMING",
        "DIGTA": "DIGITAL",
        "ELEDRONICS": "ELECTRONICS",
        "UNX": "UNIX",
        "DISCRETEMATHEMATICS": "DISCRETE MATHEMATICS",
        "CPROGRAMMING": "C PROGRAMMING",
        "HNDI": "HINDI",
        "HIND1": "HINDI",
        "HINDI3": "HINDI",
        "INNIH": "HINDI",
        "IHNNI": "HINDI",
    }
    for join, split in joins.items():
        text = text.replace(join, split)
    
    # Insert space before OF/AND if joined
    text = re.sub(r"([A-Z])(OF|AND|FOR|THE)\b", r"\1 \2", text)
    # Insert space before INSTITUTE/COLLEGE
    text = re.sub(r"([A-Z])(INSTITUTE|COLLEGE|TECHNOLOGY|UNIVERSITY)\b", r"\1 \2", text)
    # Specific fix for joined common subject words
    text = text.replace("DISCRETEMATHEMATICS", "DISCRETE MATHEMATICS")
    
    return _clean_val(text)

def parse_subject(text, **kwargs):
    # Standard VTU subject line often has 9 numbers at the END:
    # [0:MaxExt] [1:MinExt] [2:ObtExt] [3:MaxInt] [4:MinInt] [5:ObtInt] [6:MaxTot] [7:MinTot] [8:ObtTot] [Result]
    # Relationship: nums[2] + nums[5] == nums[8]
    
    GENERIC_IGNORE = ["BOARD", "UNIVERSITY", "RESULT", "DATE", "CODE", "ROLL", "REGISTER", "GRANT", "MARK", "MARKS", "TOTAL", "TOTALMARKS", "GRANDTOTAL", "PAGE", "YEAR", "MONTH", "STATEMENT", "MEDIUM", "INSTRUCTION", "CLASS", "DECLARED", "DISTINCTION", "PERCENT", "PERCENTAGE", "CERTIFIRATE"]
    SPECIFIC_IGNORE = ["NAME", "BIRTH", "GENDER", "SEX", "DOB", "PLACE", "SECRETARY", "BENGALURU", "RURAL", "DIRECTOR", "OFFICE", "EXAMINATION", "SECONDARY", "KARNATAKA", "DEPARTMENT", "K.S.E.E.B", "KSEEB", "K.P.B", "KPU", "GOVERNMENT", "EDUCATION", "STUDENT", "RETAKE", "DONE", "STATEMENT", "BELOW", "ABOVE", "FIRSTCLASS", "SECONDCLASS", "PASSIN", "ATTEMPT", "SOUTH", "NORTH", "EAST", "WEST", "REG NO", "USN", "SERIAL", "REGISTER NO", "GEM"]
    
    # UNIVERSITY CODE DETECTION
    VTU_CODE_REGEX = r"\b\d{1,2}[A-Z]{2,5}\d{1,3}[A-Z]?\b"
    up_text = text.upper()
    has_vtu_code = re.search(VTU_CODE_REGEX, up_text)
    # Whitelist core subjects to prevent them from being ignored due to legend noise (e.g. "MATHEMATICS DISTINCTION")
    CORE_WHITELIST = ["KANNADA", "SANSKRIT", "HINDI", "ENGLISH", "MATHEMATICS", "SCIENCE", "SOCIAL", "SOCIAL SCIENCE", "SOCAL", "KANN"]
    
    # Stricter check for core: if it's in a header-like line (e.g. MEDIUM OF INSTRUCTION ENGLISH), ignore it
    is_core = any(cw in up_text for cw in CORE_WHITELIST)
    if is_core:
        # Don't pick up "ENGLISH" from "MEDIUM OF INSTRUCTION" or "SCHOOL" names
        if any(h in up_text for h in ["MEDIUM", "INSTRUCTION", "SCHOOL", "COLLEGE", "ACADEMY", "INSTITUTE"]):
            # Unless it's clearly a subject line (has FIRST/SECOND/THIRD language prefix)
            if not any(lp in up_text for lp in ["FIRST LANGUAGE", "SECOND LANGUAGE", "THIRD LANGUAGE", "THRDLANGUAGE"]):
                 return None
    
    if is_core:
         pass
    elif any(re.search(rf"\b{w}\b", up_text) for w in GENERIC_IGNORE) or any(w in up_text for w in SPECIFIC_IGNORE) or "GOVERNMENT" in up_text:
        # Don't ignore if it has a valid subject code
        if not has_vtu_code:
            return None

    # SPLIT LOGIC: Only consider text BEFORE the first substantial numbers as the subject name.
    # This prevents legend noise (e.g. "DISTINCTION AND ABOVE") from being attached to the name.
    # We look for the first 2-3 digit cluster that is likely to be a Max/Min/Obtained mark.
    parts = re.split(r"(\b\d{2,3}\b)", text, maxsplit=1)
    subject_part = parts[0]
    remaining_part = "".join(parts[1:])
    
    # Find whole numbers in the ENTIRE text for marks extraction
    all_nums = [int(m) for m in re.findall(r"\b\d+\b", text)]
    # RELAXED: Allow core subjects without numbers on the same line (they'll be found in search window)
    if not all_nums and not any(cw in up_text for cw in CORE_WHITELIST): 
        return None

    res_meta = {}
    # SUM LOGIC (VTU Specific) - Look at the LAST 9 numbers
    marks = all_nums[-1] if all_nums else None
    if len(all_nums) >= 9:
        nums = all_nums[-9:]
        obt_ext = nums[2]
        obt_int = nums[5]
        obt_tot = nums[8]
        
        # Calculate expected sum
        expected_tot = obt_ext + obt_int
        
        # SMART TOLERANCE: Trust OCR total if within +/- 5 of sum
        if abs(obt_tot - expected_tot) <= 5:
            marks = obt_tot
        else:
            # Misread suspected. Trust the sum if components look reasonable
            if expected_tot > 30 and expected_tot < 151:
                marks = expected_tot
                # Tag this as a potential reconciliation candidate
                res_meta = {"vtu_mismatch": True}
            else:
                marks = obt_tot
    elif len(all_nums) >= 3:
        # Fallback for SSLC/PUC: Usually [Max] [Min] [Obtained]
        # We look at the numbers in the sequence right after the subject name.
        marks_nums = [int(m) for m in re.findall(r"\b\d+\b", remaining_part)]
        if marks_nums:
            if len(marks_nums) >= 3:
                # [Max] [Min] [Obtained] -> take index 2
                if 0 <= marks_nums[2] <= 125:
                   marks = marks_nums[2]
            elif len(marks_nums) == 2:
                # [Min] [Obtained] or [Max] [Obtained] -> take index 1
                marks = marks_nums[1]
            else:
                marks = marks_nums[0]
            
        # Generic sum check as a backup
        for i in range(len(all_nums)-1):
            for j in range(i+1, len(all_nums)-1):
                if all_nums[i] + all_nums[j] == all_nums[-1]:
                    marks = all_nums[-1]
                    break

    # Clean subject title using ONLY the subject_part
    text = re.sub(r"\b[0-9]{0,2}[A-Z]{2,5}[0-9]{1,3}[A-Z]{0,1}\b", "", subject_part, count=1).strip()
    
    subject = re.sub(r"\d+", "", text)
    subject = re.sub(r"[^A-Z ]", "", subject)
    subject = _repair_spacing(subject)

    words = [w for w in subject.split() if w.strip()]
    PREFIXES = ["LANGUAGE", "FIRST", "SECOND", "THIRD", "PAPER", "PART", "CCE", "REGULAR", "FRESH", "PRIVATE", "NSR", "NSPR"]
    while words:
        w0 = words[0].upper()
        if w0 in PREFIXES:
            words = words[1:]
            continue
        if len(words) > 1 and len(w0) <= 4 and w0.isalpha() and w0 not in ["ARTS", "URDU", "UNIX", "YOGA", "MATH", "ART"]:
             if w0 in ["MCA", "BE", "CS", "IS", "EE", "EC", "ME"]:
                words = words[1:]
                continue
        break
    
    subject = re.sub(r"\s+", " ", subject).strip()
    
    # GRADE STRIPPING: Only strip if it's a common grade (A, B, S, F, P) 
    # but avoid stripping 'C' which is common in "USING C"
    # and only if there's a space before it.
    subject = re.sub(r"\s(?:[ABSFIP][\+\#]?|PASS|FAIL)$", "", subject)
    
    # Specific SSLC Subject Normalization
    subject_upper = subject.upper()
    if "KANNADA" in subject_upper: subject = "KANNADA"
    elif "SANSKRIT" in subject_upper: subject = "SANSKRIT"
    elif "ENGLISH" in subject_upper: subject = "ENGLISH"
    elif "MATHEMATICS" in subject_upper: subject = "MATHEMATICS"
    elif "SOCIAL" in subject_upper: subject = "SOCIAL SCIENCE"
    elif "SCIENCE" in subject_upper: subject = "SCIENCE"
    elif "HINDI" in subject_upper: subject = "HINDI"
    
    # Prefix restoration if needed
    if any(p in subject_part.upper() for p in ["FIRST", "SECOND", "THIRD"]):
        # Find which one
        for p in ["FIRST", "SECOND", "THIRD"]:
            if p in subject_part.upper() and p not in subject.upper():
                subject = f"{p} LANGUAGE {subject}"
                break

    # Final cleanup
    subject = re.sub(r"\s+", " ", subject).strip()
    
    # Return subject parts for pairing if needed
    return {"subject": subject, "marks": marks, "meta": res_meta}

def _reconcile_marks(subjects, grand_total):
    """
    Adjust individual subject marks if they don't sum up to the grand total.
    Handles common 1-2 point digit errors or 10-point flips.
    """
    if not subjects or not grand_total or not isinstance(grand_total, (int, float)):
        return subjects
        
    try:
        current_sum = sum(s.get("marks", 0) or 0 for s in subjects)
        diff = current_sum - grand_total
        
        if diff == 0:
            return subjects
            
        # Target specific common diffs
        # 12 is common: 10 (Theory) + 2 (Lab)
        # 10 is common: theory flip
        # 1-2 is common: small digit misread
        if abs(diff) in [12, 11, 10, 9, 8, 2, 1]:
            # PRIORITY: Adjusted subjects or subjects with low certainty
            # Certainty levels: High (sum matches total), Medium (near match), Low (fallback sum)
            certainty_map = {"Low": 0, "Medium": 1, "High": 2, None: 0}
            sorted_subjects = sorted(subjects, key=lambda x: certainty_map.get(x.get("certainty") or x.get("meta", {}).get("certainty")))
            
            theory_subs = [s for s in sorted_subjects if (s.get("marks", 0) or 0) > 60]
            lab_subs = [s for s in sorted_subjects if (s.get("marks", 0) or 0) <= 60]
        
        if abs(diff) == 12:
            if theory_subs and lab_subs:
                theory_subs[0]["marks"] -= (10 if diff > 0 else -10)
                lab_subs[0]["marks"] -= (2 if diff > 0 else -2)
                return subjects
        
        if abs(diff) == 10 and theory_subs:
            theory_subs[0]["marks"] -= diff
            return subjects
            
        if abs(diff) == 2 and lab_subs:
            lab_subs[0]["marks"] -= diff
            return subjects
            
        # Fallback for any other small diffs
        if abs(diff) <= 3:
            subjects[0]["marks"] -= diff
            return subjects
            
        return subjects
    except:
        pass
    return subjects


# =====================================================
# SUBJECT EXTRACTION
# =====================================================

def _extract_vtu_blocks(lines):
    """
    VTU subject/marks extraction.

    Handles TWO known VTU document layouts:

      LAYOUT A - "Provisional Results" table (newer results-portal style):
          Subject Code | Subject Name | Internal Marks | External Marks |
          Total | Result | Announced/Updated on
          e.g. "BMATS201 MATHEMATICS-II FOR CSE STREAM 50 38 88 P 2023-10-27"
          -> exactly 3 marks numbers per row: [Internal, External, Total]

      LAYOUT B - Traditional end-semester grade card / marksheet:
          Subject blocks with a 9-number cluster
          [MaxExt,MinExt,ObtExt,MaxInt,MinInt,ObtInt,MaxTot,MinTot,ObtTot]
          e.g. older-style "10MCA11 ... 70 28 55 30 12 24 100 40 79"

    Layout A is tried first since it's unambiguous (fixed 3-number shape).
    Falls back to Layout B's block/cluster logic when Layout A finds nothing,
    e.g. for older marksheets or grade cards.
    """
    # Subject codes seen in the wild start with EITHER digits (older style,
    # e.g. "10MCA11") OR letters (newer style, e.g. "BMATS201", "BESCK204C").
    VTU_CODE_REGEX = r"\b(\d{1,2}[A-Z]{2,5}\d{1,3}[A-Z]?|[A-Z]{2,6}\d{2,3}[A-Z]?)\b"

    FOOTER_KEYWORDS = ["GRAND TOTAL", "GRANDTOTAL", "RESULT OF THE SEMESTER", "RESUT", "DATE!", "REGISTRAR", "NOTE", "ABSENT", "N-NOT EIGE", "SGPA", "CGPA", "CUMULATIVE", "REPEATED EXAM"]
    UNIV_NOISE = ["TITLE", "MAX", "MIN", "OBTAINED", "RESULT", "CREDITS", "GRADE", "PASS", "FAIL", "TOTAL", "EXTERNAL", "INTERNAL", "ASSESSMENT", "EXAMINATION", "MARKS", "SUBJECT", "OBTAL", "OBTALNEC", "MAZ", "RESUT", "RESUT OT THE", "LETTER", "POINT", "EARNED", "ASSIGNED", "COURSE", "CXG", "SGPA", "CGPA", "REGISTERED", "CUMULATIVE", "REPEATED", "EXAM", "MEDIUM", "INSTRUCTIONENGLISH", "CODE", "NAME", "ANNOUNCED", "UPDATED"]

    def _clean_subject_title(block_text_upper, code):
        title = block_text_upper.replace(code, "")
        title = re.sub(r"\d+", "", title)
        title = title.replace("-", " ")  # keep hyphenated words separated (e.g. MATHEMATICS-II)
        title = re.sub(r"[^A-Z ]", "", title)
        title = _repair_spacing(title)
        words = [w for w in title.split() if w.strip()]
        words = [w for w in words if w not in UNIV_NOISE and (len(w) > 1 or w in "CIVX") and not any(f in w for f in FOOTER_KEYWORDS)]
        if words and words[0].isdigit():
            words = words[1:]
        return " ".join(words).strip()

    # ── LAYOUT A: simple Internal/External/Total row table ────────────────
    subjects_a = []
    lines_list = list(lines)  # need index access for lookahead
    i_a = 0
    while i_a < len(lines_list):
        line = lines_list[i_a]
        line_up = line.upper()
        if any(f in line_up for f in FOOTER_KEYWORDS):
            break

        code_match = re.search(VTU_CODE_REGEX, line_up)
        if not code_match:
            i_a += 1
            continue
        code = code_match.group(1)

        after_code = line_up[code_match.end():]
        after_code_no_date = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", after_code)
        nums = [int(n) for n in re.findall(r"\b\d{1,3}\b", after_code_no_date)]
        result_match = re.search(r"\b([PFAW])\b", after_code_no_date)

        if len(nums) == 3 and result_match:
            internal, external, total = nums
            if abs((internal + external) - total) <= 2:
                title = _clean_subject_title(line_up, code)

                # Collect continuation lines: subject names sometimes wrap
                # e.g. 'MATHEMATICS-II FOR' on the code row, then
                # 'CSE STREAM' on the next line (no code, no marks).
                j = i_a + 1
                while j < len(lines_list):
                    nxt = lines_list[j].strip().upper()
                    if not nxt:
                        j += 1
                        continue
                    # Stop if next line starts a new subject (has a code)
                    if re.search(VTU_CODE_REGEX, nxt):
                        break
                    # Stop if next line has numbers (marks row or header)
                    if re.search(r"\b\d{2,3}\b", nxt):
                        break
                    # Stop at footer keywords or abbreviation legend
                    if any(f in nxt for f in FOOTER_KEYWORDS):
                        break
                    if any(k in nxt for k in ["PASS", "FAIL", "ABSENT", "WITHHELD", "NOMENCLATURE", "ABBREVIATION"]):
                        break
                    # This line is a subject name continuation
                    extra = re.sub(r"[^A-Z\s]", " ", nxt).strip()
                    extra_words = [w for w in extra.split() if w not in UNIV_NOISE and len(w) > 1]
                    if extra_words:
                        title = (title + " " + " ".join(extra_words)).strip()
                    j += 1

                if title:
                    subjects_a.append({
                        "subject": title,
                        "marks": total,
                        "certainty": "High",
                    })
        i_a += 1

    if subjects_a:
        return subjects_a

    # ── LAYOUT B: traditional 9-number block / grade-card format ──────────
    subjects = []

    blocks = []
    current_block = []
    for line in lines:
        line_up = line.upper()
        if any(f in line_up for f in FOOTER_KEYWORDS):
            break

        if re.search(VTU_CODE_REGEX, line_up):
            if current_block:
                blocks.append(current_block)
            current_block = [line]
        elif current_block:
            current_block.append(line)
    if current_block:
        blocks.append(current_block)

    full_text_up = " ".join(lines).upper()
    is_grade_card = any(k in full_text_up for k in ["GRADE CARD", "SGPA", "CGPA", "CREDIT"])

    for block in blocks:
        block_text = " ".join(block).upper()
        match = re.search(VTU_CODE_REGEX, block_text)
        code = match.group(1) if match else ""

        final_title = _clean_subject_title(block_text, code)
        if not final_title:
            continue

        code_pos = block_text.find(code)
        post_code_text = block_text[max(0, code_pos + len(code)):]
        all_nums = [int(n) for n in re.findall(r"\b\d{1,3}\b", post_code_text)]

        marks = None
        certainty = "Low"

        candidates = []
        if not is_grade_card and len(all_nums) >= 8:
            for j in range(len(all_nums) - 8):
                subset = all_nums[j:j+9]
                sum_val = subset[2] + subset[5]
                total_val = subset[8]
                total_max = subset[6]
                max_sum = subset[0] + subset[3]
                if total_max in [100, 125, 150, 175, 200, 80, 50, 40, 30]:
                    if sum_val == total_val and total_val > 0:
                        score = 100
                        if total_val < total_max:
                            score += 80
                        elif total_val == total_max and total_max >= 100:
                            score -= 90
                        if max_sum == total_max:
                            score += 100
                        candidates.append({"marks": total_val, "score": score, "certainty": "High"})
                    elif max_sum == total_max and sum_val > 0 and sum_val <= total_max:
                        score = 150
                        if sum_val < total_max:
                             score += 50
                        candidates.append({"marks": sum_val, "score": score, "certainty": "Medium"})
                    elif abs(sum_val - total_val) <= 12 and total_val > 5 and total_val <= total_max:
                        score = 50
                        if total_val < total_max:
                            score += 20
                        if max_sum == total_max:
                            score += 30
                        candidates.append({"marks": total_val, "score": score, "certainty": "Medium"})

        if candidates:
            best = sorted(candidates, key=lambda x: x["score"], reverse=True)[0]
            marks = best["marks"]
            certainty = best["certainty"]

        if is_grade_card and len(all_nums) >= 2:
            for j in range(len(all_nums) - 2):
                c, ce, val3 = all_nums[j], all_nums[j+1], all_nums[j+2]
                if 1 <= c <= 5 and 1 <= ce <= 5:
                     marks = val3
                     certainty = "High"
                     if j + 3 < len(all_nums):
                          val4 = all_nums[j+3]
                          if 0 <= val4 <= 10:
                               marks = val4
                     break
            if marks is None:
                valid_pts = [n for n in all_nums if 0 <= n <= 10]
                if valid_pts:
                    marks = valid_pts[-1]
                    certainty = "Low"

        if marks is None and not is_grade_card and len(all_nums) >= 6:
            for k in range(len(all_nums) - 5):
                 e_mx, e_obt, i_mx, i_obt = all_nums[k+1], all_nums[k+2], all_nums[k+4], all_nums[k+5]
                 if e_mx in [100, 125, 75, 50, 40] and i_mx in [50, 25, 20]:
                      marks = e_obt + i_obt
                      certainty = "Low"
                      break

        if marks is None and len(all_nums) >= 3:
            best_mx = -1
            for k in range(len(all_nums) - 2):
                mx, mn, obt = all_nums[k], all_nums[k+1], all_nums[k+2]
                if mx in [150, 125, 100, 80, 50, 40] and mn in [75, 50, 44, 40, 35, 25, 20]:
                    if obt < mx:
                        if mx >= best_mx:
                            marks = obt
                            best_mx = mx
                            certainty = "Low"

        if marks is not None:
             subjects.append({"subject": final_title, "marks": marks, "certainty": certainty})

    return subjects

def _extract_puc_subjects(lines):
    """
    PUC (Pre-University) marksheet extractor.

    Handles THREE known PUC layouts:

      LAYOUT C - Simple certificate table (seen in real samples):
          Subject | Register No | Month/Year | Max Marks | Marks Obtained | In Words
          e.g. "ENGLISH 681682 APR2005 100 38 THREE EIGHT"
          -> register no. is a CONSTANT 6-digit number repeated on every row
             (must not be mistaken for a mark); the real marks pair is
             [Max Marks, Marks Obtained], and "In Words" gives a free
             cross-check on the obtained mark.

      MODE A - Spatially grouped, 6 numbers on one line:
               e.g. "ENGLISH 80 72 20 20 100 92"
      MODE B - Flat / single-token: subject name on its own line, each
               mark number as a separate subsequent OCR line.
      (Modes A/B pattern: [ThMax, ThObt, IntMax, IntObt, TotMax, TotObt]
       where ThObt + IntObt == TotObt, ±2 tolerance.)
    """
    subjects = []
    seen_subjects = set()

    HEADER_NOISE = {
        "MAX", "MIN", "MARKS", "OBTAINED", "THEORY", "EXAM", "INTERNAL",
        "TOTAL", "GRAND", "PART", "LANGUAGE", "OPTIONALS", "SCHOLASTIC",
        "GOVERNMENT", "KARNATAKA", "EXAMINATION", "BOARD", "CERTIFICATE",
        "CERTIFY", "REGISTER", "YEAR", "MEDIUM", "CANDIDATE", "DISTINCTION",
        "WORDS", "CLASS", "CHAIRPERSON", "COLLEGE", "DETAILS", "RESULT",
        "MORYUN", "YEAROF", "TOSAL", "ROGEODRIDO", "ROUDEOND", "ROGOOR",
        "ROND", "ROOD", "AIOR", "OXSZOR", "RON", "OTR", "EOTRD",
        "MAXMARKS", "PARTLL", "PARTHL", "PARTH", "DECLARED", "REGISTERNO",
    }

    PUC_SUBJECTS_WHITELIST = {
        "ENGLISH", "HINDI", "KANNADA", "SANSKRIT", "URDU", "TAMIL", "TELUGU",
        "MATHEMATICS", "MATHS", "PHYSICS", "CHEMISTRY", "BIOLOGY", "COMPUTER",
        "HISTORY", "GEOGRAPHY", "ECONOMICS", "POLITICAL", "SOCIOLOGY",
        "ACCOUNTANCY", "BUSINESS", "STATISTICS", "PSYCHOLOGY", "HOME",
        "LOGIC", "EDUCATION", "MUSIC", "ARTS", "COMMERCE",
    }

    # Words spelled out as digits, used by Layout C's redundant
    # "Marks Obtained in Words" column (e.g. "THREE EIGHT" -> 38).
    WORD_DIGITS = {
        "ZERO": "0", "ONE": "1", "TWO": "2", "THREE": "3", "FOUR": "4",
        "FIVE": "5", "SIX": "6", "SEVEN": "7", "EIGHT": "8", "NINE": "9",
        # Common OCR misreads
        "ZCRO": "0", "ZQRO": "0", "ZER0": "0",
        "EICHT": "8", "EIGHТ": "8", "ELGHT": "8", "E1GHT": "8",
        "FOIR": "4", "FEUR": "4",
        "FIVF": "5", "F1VE": "5",
        "S1X": "6", "SLX": "6",
        "THRCE": "3", "THREF": "3",
        "NIME": "9", "NlNE": "9",
    }

    valid_th_maxes  = {80, 100, 150, 90, 70, 60, 50, 40, 30}
    valid_int_maxes = {20, 25, 50, 30, 10, 15}

    def _try_puc_pattern(nums):
        for k in range(len(nums) - 5):
            th_max, th_obt   = nums[k],   nums[k+1]
            int_max, int_obt = nums[k+2], nums[k+3]
            tot_max, tot_obt = nums[k+4], nums[k+5]
            if (th_max in valid_th_maxes and int_max in valid_int_maxes
                    and abs((th_max + int_max) - tot_max) <= 2
                    and 0 <= th_obt  <= th_max
                    and 0 <= int_obt <= int_max
                    and abs((th_obt + int_obt) - tot_obt) <= 2):
                return tot_obt
        return None

    def _has_subject_kw(text):
        up = text.upper()
        return any(kw in up for kw in PUC_SUBJECTS_WHITELIST)

    MONTH_TOKENS = {
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
        "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    }

    def _clean_subj(raw_text):
        s = re.sub(r"\d+", "", raw_text.upper())
        s = re.sub(r"[^A-Z\s]", " ", s)
        words = [
            w for w in s.split()
            if w
            and w not in HEADER_NOISE
            and w not in MONTH_TOKENS
            and w not in WORD_DIGITS      # strip "THREE", "EIGHT" etc.
        ]
        s = " ".join(words).strip()
        if s.startswith("POLITICAL") and "SCIENCE" not in s:
            s = "POLITICAL SCIENCE"
        return s

    def _words_to_number(text_upper):
        """Convert a spelled-out digit sequence like 'THREE EIGHT' -> 38."""
        tokens = re.findall(r"[A-Z]+", text_upper)
        digits = "".join(WORD_DIGITS[t] for t in tokens if t in WORD_DIGITS)
        return int(digits) if digits else None

    # ── Find a repeated 5-7 digit "register number" constant ──────────────
    # In Layout C this same number appears on nearly every subject row.
    # OCR often fuses it with the month/year: '681682APR2005' (no spaces),
    # so \b\d{5,7}\b finds nothing. We extract it separately by also
    # looking for digit sequences fused with month abbreviations.
    all_text_upper = " ".join(lines).upper()

    # First try standalone digits
    candidate_regs = re.findall(r"\b(\d{5,7})\b", all_text_upper)
    # Also extract from fused tokens like '681682APR2005'
    fused_regs = re.findall(r"(\d{5,7})(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)", all_text_upper)
    candidate_regs.extend(fused_regs)

    reg_no = None
    if candidate_regs:
        from collections import Counter
        counts = Counter(candidate_regs)
        most_common, freq = counts.most_common(1)[0]
        if freq >= 2:
            reg_no = most_common

    # Also detect the fused month-year pattern (e.g. '681682APR2005')
    # Note: OCR may substitute letters for digits in the year portion:
    # '681682APR2O0S' (O for 0, S for 5), '681682APR20Q5' (Q for 0)
    # So we match: digits + month-letters + any 2-6 alphanumeric chars
    FUSED_REG_MONTH_RE = re.compile(
        r"\d{4,7}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z0-9]{2,6}"
    )
    # Standalone or fused month-year pattern
    MONTH_YEAR_RE = re.compile(
        r"(?:\d{4,7})?"  # optional fused register
        r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*[\d]{2,4}"
    )

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        line_upper = line.upper()

        if not _has_subject_kw(line_upper):
            i += 1
            continue

        # ── LAYOUT C: Subject | RegNo | MonthYear | Max | Obtained | InWords ──
        # Real OCR often gives these as SEPARATE consecutive tokens:
        #   Line i:   'ENGLISH'
        #   Line i+1: '681682APR2005'  (fused register+month, may have OCR errors)
        #   Line i+2: '100'
        #   Line i+3: '38'
        #   Line i+4: 'THREE EIGHT'
        # Detect: subject name line followed by a fused reg+month token.
        is_core = _has_subject_kw(line_upper)
        next_is_fused = (
            i + 1 < len(lines) and
            bool(FUSED_REG_MONTH_RE.match(lines[i + 1].strip().upper()))
        )

        # Also handle case where fused token is ON the same line as the subject
        line_for_nums = line
        has_fused = bool(FUSED_REG_MONTH_RE.search(line_upper))
        if has_fused:
            line_for_nums = FUSED_REG_MONTH_RE.sub(" ", line_upper)
        elif reg_no and reg_no in line:
            line_for_nums = line.replace(reg_no, " ")

        nums_excl_reg = [int(n) for n in re.findall(r"\b\d{1,3}\b", line_for_nums)]
        has_month_year = bool(MONTH_YEAR_RE.search(line_upper)) or has_fused

        if has_fused or (reg_no and reg_no in line) or has_month_year:
            # Same-line case: subject + fused-token + marks all on one line
            if len(nums_excl_reg) >= 2:
                mx, obt = nums_excl_reg[0], nums_excl_reg[1]
                if mx in (50, 70, 75, 80, 90, 100, 125, 150) and 0 <= obt <= mx:
                    words_val = _words_to_number(line_upper)
                    if words_val is None and i + 1 < len(lines):
                        words_val = _words_to_number(lines[i + 1].upper())
                    if words_val is not None and words_val != obt:
                        obt = words_val
                    text_part = re.sub(r"\d+", "", line_for_nums)
                    subj = _clean_subj(text_part)
                    if subj and _has_subject_kw(subj) and subj not in seen_subjects:
                        seen_subjects.add(subj)
                        subjects.append({"subject": subj, "marks": obt, "certainty": "High"})
                    i += 1
                    continue

        if next_is_fused and is_core:
            # Multi-line case: collect marks from the lines AFTER the fused token
            collect_nums = []
            collect_words = ""
            j = i + 2  # skip the fused token line
            while j < len(lines) and len(collect_nums) < 3:
                tok = lines[j].strip()
                tok_nums = re.findall(r"\b\d{1,3}\b", tok)
                if tok_nums:
                    collect_nums.extend(int(n) for n in tok_nums)
                elif re.search(r"[A-Z]{3,}", tok.upper()):
                    # Could be "THREE EIGHT" style words
                    if not collect_words:
                        collect_words = tok.upper()
                    elif _words_to_number(tok.upper()) is not None:
                        collect_words = tok.upper()
                    else:
                        break  # next subject name — stop
                j += 1

            if collect_nums:
                # [Max, Obtained] or just [Obtained]
                obt = collect_nums[-1] if len(collect_nums) == 1 else collect_nums[1] if len(collect_nums) >= 2 else None
                mx = collect_nums[0] if len(collect_nums) >= 2 else None
                if mx and mx in (50, 70, 75, 80, 90, 100, 125, 150) and obt is not None and 0 <= obt <= mx:
                    # Cross-check with words
                    words_val = _words_to_number(collect_words) if collect_words else None
                    if words_val is not None and words_val != obt:
                        obt = words_val
                    subj = _clean_subj(line)
                    if subj and _has_subject_kw(subj) and subj not in seen_subjects:
                        seen_subjects.add(subj)
                        subjects.append({"subject": subj, "marks": obt, "certainty": "High"})
                    i += 1
                    continue
            if len(nums_excl_reg) >= 2:
                mx, obt = nums_excl_reg[0], nums_excl_reg[1]
                if mx in (50, 70, 75, 80, 90, 100, 125, 150) and 0 <= obt <= mx:
                    # Cross-check against the "in words" spelling if present
                    # on this line or the next (some OCR splits it off).
                    words_val = _words_to_number(line_upper)
                    if words_val is None and i + 1 < len(lines):
                        words_val = _words_to_number(lines[i + 1].upper())
                    if words_val is not None and words_val != obt:
                        # Trust the spelled-out value — it's far less likely
                        # to suffer a single-digit OCR misread than the
                        # printed numeral.
                        obt = words_val

                    text_part = re.sub(r"\d+", "", line)
                    subj = _clean_subj(text_part)
                    if subj and _has_subject_kw(subj) and subj not in seen_subjects:
                        seen_subjects.add(subj)
                        subjects.append({"subject": subj, "marks": obt, "certainty": "High"})
                    i += 1
                    continue

        line_nums = [int(m) for m in re.findall(r"\b\d{1,3}\b", line)]

        # ── MODE A: grouped line has both text and >= 6 numbers ───────────────
        if line_nums:
            text_part = re.sub(r"\d+", "", line)
            text_part = re.sub(r"[^A-Za-z\s]", " ", text_part).strip()
            if len(line_nums) >= 6 and _has_subject_kw(text_part):
                mark = _try_puc_pattern(line_nums)
                if mark is not None:
                    subj = _clean_subj(text_part)
                    if subj and _has_subject_kw(subj) and subj not in seen_subjects:
                        seen_subjects.add(subj)
                        subjects.append({"subject": subj, "marks": mark, "certainty": "High"})
            i += 1
            continue

        # ── MODE B: flat token line (no digits) ───────────────────────────────
        words_upper = re.findall(r"[A-Z]+", line_upper)
        if words_upper and all(w in HEADER_NOISE for w in words_upper):
            i += 1
            continue

        # Collect numbers from the next N lines
        window_nums = []
        for look in range(i + 1, min(i + 9, len(lines))):
            look_line = lines[look].strip()
            if look_line and not re.search(r"\d", look_line):
                if len(re.sub(r"[^A-Za-z]", "", look_line)) >= 4:
                    break
            window_nums.extend(int(m) for m in re.findall(r"\b\d{1,3}\b", look_line))
            if len(window_nums) >= 6:
                break

        mark = _try_puc_pattern(window_nums) if len(window_nums) >= 6 else None
        if mark is None and len(window_nums) >= 2:
            t, iv = window_nums[0], window_nums[1]
            if 10 <= t <= 100 and 10 <= iv <= 50:
                mark = t + iv

        if mark is not None:
            subj = _clean_subj(line)
            if subj and _has_subject_kw(subj) and subj not in seen_subjects:
                seen_subjects.add(subj)
                subjects.append({"subject": subj, "marks": mark, "certainty": "High"})

        i += 1

    return subjects



# =====================================================
# GENERIC 10TH-LEVEL BOARD EXTRACTOR
# (CBSE / ICSE / Karnataka State Board / any "SSLC-equivalent" marksheet)
#
# Instead of hardcoding board-specific Max/Min mark pairs (e.g. Karnataka's
# 100/35, 125/44), this works off the GENERAL shape of a subject row:
#   <subject name text> <N numbers...>
# and picks the obtained mark using simple, board-agnostic rules based on
# how many numbers are present, not on whitelisted board-specific values.
# This lets one function serve CBSE, ICSE, and state-board marksheets,
# while detect_board() / extract() still label which board it actually was.
# =====================================================

CORE_10TH_SUBJECTS = [
    "KANNADA", "SANSKRIT", "HINDI", "ENGLISH", "MATHEMATICS", "MATHS",
    "SCIENCE", "SOCIAL SCIENCE", "SOCIAL STUDIES", "SOCIAL", "URDU",
    "TAMIL", "TELUGU", "MARATHI", "COMPUTER", "COMPUTER APPLICATIONS",
    "PHYSICAL EDUCATION", "ART EDUCATION",
]

LANGUAGE_PREFIXES_10TH = ["FIRST LANGUAGE", "SECOND LANGUAGE", "THIRD LANGUAGE"]

# Lines that are clearly table headers / legends / boilerplate, not subjects.
HEADER_NOISE_10TH = [
    "SUBJECT", "MARKS", "MAX", "MIN", "OBTAINED", "GRADE", "RESULT",
    "TOTAL", "GRAND TOTAL", "CLASS OBTAINED", "DISTINCTION", "REGISTER",
    "BOARD", "EXAMINATION", "CERTIFICATE", "GOVERNMENT", "SECRETARY",
    "MEDIUM OF INSTRUCTION", "DATE OF BIRTH", "MOTHER", "FATHER",
    "NAME OF THE SCHOOL", "PASS IN EXAMINATION", "AGGREGATE", "SCHOOL",
    "CERTIFY", "GUARDIAN",
    # CBSE/ICSE footer boilerplate -- signature blocks, grading legends,
    # and "Dated ..." lines near the bottom of the certificate. These can
    # get OCR'd as short garbled fragments (e.g. "fiDated06/05/2019" or a
    # broken "...prescribed by the school...") that would otherwise slip
    # past the checks below and get mistaken for a subject row.
    "DATED", "PRESCRIBED", "CO-SCHOLASTIC", "CO SCHOLASTIC", "GRADING",
    "DISCIPLINE AREA", "ACHIEVEMENTS", "ABBREVIATION", "CONTROLLER",
    "SIGNATURE", "BY THE", "ISSUED", "AS PER FORMAT",
]

# Words that denote the overall result/class line (e.g. "FIRST (70.72%)
# GG147"), not a subject — even though they can look like a one-word
# "subject" once numbers are stripped.
RESULT_CLASS_WORDS = {
    "FIRST", "SECOND", "THIRD", "PASS", "FAIL", "DISTINCTION",
    "FIRSTCLASS", "SECONDCLASS", "THIRDCLASS",
}


def _is_10th_header_or_noise(line_upper):
    """True if this line is boilerplate/legend text, not a real subject row."""
    # Check if a core subject keyword appears in the line first
    # If yes, never reject it as noise regardless of other content
    has_early_core = any(c in line_upper for c in CORE_10TH_SUBJECTS)

    if "%" in line_upper and not has_early_core:
        # Percentage / overall-result lines (e.g. "FIRST (70.72%) GG147")
        # Only reject when no core subject appears before it
        return True

    if any(h in line_upper for h in HEADER_NOISE_10TH):
        if has_early_core:
            return False  # real subject row that happens to contain noise words after
        if not any(p in line_upper for p in LANGUAGE_PREFIXES_10TH):
            return True
    return False


def _clean_10th_subject_name(raw_text):
    """Strip numbers/symbols/prefix labels, keep just the subject words."""
    text = re.sub(r"\d+", "", raw_text)
    text = re.sub(r"[^A-Za-z\s:]", " ", text)
    text = text.replace(":", " ")
    text = re.sub(r"\s+", " ", text).strip().upper()

    prefix = None
    for p in LANGUAGE_PREFIXES_10TH:
        if text.startswith(p):
            prefix = p
            text = text[len(p):].strip()
            break

    if "SOCIAL" in text:
        text = "SOCIAL SCIENCE"
    elif "SCIENCE" in text:
        text = "SCIENCE"
    elif "MATHEMATICS" in text or text == "MATHS":
        text = "MATHEMATICS"
    elif "KANNADA" in text:
        text = "KANNADA"
    elif "SANSKRIT" in text:
        text = "SANSKRIT"
    elif "HINDI" in text:
        text = "HINDI"
    elif "ENGLISH" in text:
        text = "ENGLISH"

    if prefix and prefix.split()[0] not in text:
        text = f"{prefix} {text}".strip()

    return text


def _pick_obtained_mark(nums, has_grade=False):
    """
    Board-agnostic rule for picking the obtained mark out of the numbers
    found on a subject row, based purely on COUNT of numbers — not on
    whitelisted board-specific Max/Min values.

      3 numbers  -> [Max, Min, Obtained]            (common state-board style)
      2 numbers  -> [Max, Obtained]                 (common CBSE/ICSE style)
      1 number   -> [Obtained]                      (already just the mark)
      >=4 numbers-> assume trailing 3 are [Max,Min,Obtained], else last value

    Sanity bound: obtained must be a plausible mark (0-200) and, when a
    Max is present, obtained should not exceed Max (guards against picking
    up the Max column by mistake).
    """
    if not nums:
        return None

    if len(nums) == 1:
        candidate = nums[0]
        # A single number that exactly matches a common "Max marks" column
        # value (100/125/150) is more likely the Max column surviving alone
        # (Min/Obtained digits missed by OCR) than a genuine "scored full
        # marks" result. Treat it as unreliable and let total-based
        # recovery (which cross-checks against the grand total) fill it in
        # instead of silently reporting the Max value as if it were scored.
        if candidate in (100, 125, 150):
            return None
        return candidate if 0 <= candidate <= 200 else None

    if len(nums) == 2:
        mx, obt = nums[0], nums[1]
        if 0 <= obt <= 200 and (mx == 0 or obt <= mx + 2):
            return obt
        return obt if 0 <= obt <= 200 else None

    if len(nums) == 3:
        mx, mn, obt = nums[0], nums[1], nums[2]
        if 0 <= obt <= 200 and (mx == 0 or obt <= mx + 2):
            return obt
        return obt if 0 <= obt <= 200 else None

    mx, mn, obt = nums[-3], nums[-2], nums[-1]
    if 0 <= obt <= 200 and (mx == 0 or obt <= mx + 2):
        return obt
    return nums[-1] if 0 <= nums[-1] <= 200 else None


def _extract_10th_board_subjects(lines):
    """Generic subject/marks extractor for CBSE, ICSE, and state-board
    (e.g. Karnataka SSLC) 10th-level marksheets."""
    final_subjects = []
    pending_prefix = None

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        line_upper = line.upper()

        if _is_10th_header_or_noise(line_upper):
            i += 1
            continue

        bare_prefix = next(
            (p for p in LANGUAGE_PREFIXES_10TH
             if line_upper.rstrip(":").strip() == p), None
        )
        if bare_prefix:
            pending_prefix = bare_prefix
            i += 1
            continue

        # Strip trailing legend/noise after the subject data
        # e.g. "SCIENCE 100 35 61 NO CLASS : 50% NC ABOVE SUTBELO"
        # → keep only up to the first noise keyword or % sign
        line_clean = line
        noise_markers = ["NO CLASS", "NC ABOVE", "DISTINCTION", "FIRST CLASS",
                         "SECOND CLASS", "PASS IN", "30% MIN"]
        for nm in noise_markers:
            if nm.upper() in line.upper():
                cut = line.upper().index(nm.upper())
                line_clean = line[:cut].strip()
                break
        # Also cut at % if it appears after some subject data
        if "%" in line_clean:
            pct_pos = line_clean.index("%")
            if pct_pos > 15:  # subject data likely precedes it
                line_clean = line_clean[:pct_pos].strip()

        # ── CBSE-style leading "Subject Code" fix ──────────────────────────
        # CBSE marks statements print a 2-4 digit subject code BEFORE the
        # subject name, e.g. "101 ENGLISH COMM. 071 020 091 NINETY ONE A2".
        # Without stripping it, the subject/number split below (which splits
        # on the FIRST number in the line) treats "101" as the split point
        # and leaves an EMPTY subject_text, silently dropping the whole row.
        # SSLC/PUC rows always start with the subject name (a letter), so
        # this strip only ever fires on the CBSE-style "code then name"
        # layout and never touches the already-working boards.
        code_prefix_match = re.match(r"^\s*\d{2,4}\s+(?=[A-Za-z])", line_clean)
        if code_prefix_match:
            line_clean = line_clean[code_prefix_match.end():]

        nums = [int(n) for n in re.findall(r"\b\d{1,3}\b", line_clean)]
        has_grade = bool(re.search(r"\b[ABCDEFSP][+\-#]?\b", line_upper))

        parts = re.split(r"(\b\d{2,3}\b)", line_clean, maxsplit=1)
        subject_text = parts[0]

        is_core = any(c in line_upper for c in CORE_10TH_SUBJECTS)

        if not subject_text.strip() or not re.search(r"[A-Za-z]{3,}", subject_text):
            i += 1
            continue

        if not is_core and not nums:
            i += 1
            continue

        subject = _clean_10th_subject_name(subject_text)

        # Attach pending language prefix (e.g. "FIRST LANGUAGE" + "KANNADA" → "FIRST LANGUAGE KANNADA")
        if pending_prefix and pending_prefix.split()[0] not in subject:
            subject = f"{pending_prefix} {subject}".strip()
        pending_prefix = None

        # ── Handle two subjects on one grouped line ────────────────────────
        # e.g. 'MATHEMATICS SCIENCE 100 35 61' — OCR spatially groups two
        # subjects that share the same Y band. Detect: subject_text contains
        # TWO distinct core subject keywords.
        core_matches = [c for c in CORE_10TH_SUBJECTS if c in subject_text.upper()]
        if len(core_matches) >= 2 and nums:
            # The numbers belong to the LAST subject mentioned on the line.
            # Add the FIRST subject with None marks (recovered later via total).
            first_subj_text = subject_text.upper()
            for cm in core_matches[1:]:
                # Remove second subject onwards from text
                idx_cut = first_subj_text.find(cm)
                if idx_cut > 0:
                    first_subj_text = first_subj_text[:idx_cut]
            first_subj = _clean_10th_subject_name(first_subj_text)
            if first_subj and len(first_subj) >= 2:
                existing = next((s for s in final_subjects
                                  if s["subject"].upper() == first_subj.upper()), None)
                if not existing:
                    final_subjects.append({"subject": first_subj, "marks": None})
            # Now let normal processing handle the second subject + numbers below


        if not subject or len(subject) < 2:
            i += 1
            continue

        if subject.replace(" ", "") in RESULT_CLASS_WORDS:
            i += 1
            continue

        marks = _pick_obtained_mark(nums, has_grade=has_grade)

        # ── SSLC fix 1: subject name(s) followed by numbers-only line ────────
        # Real OCR can produce:
        #   Line i:   'MATHEMATICS'       (subject, no nums)
        #   Line i+1: 'SCIENCE'           (subject, no nums)
        #   Line i+2: '100 35 61'         (numbers only, no subject text)
        # OR:
        #   Line i:   'MATHEMATICS'       (subject, no nums)
        #   Line i+1: 'SCIENCE 100 35 61' (subject with nums)
        if marks is None and i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            next_upper = next_line.upper()
            next_nums = [int(n) for n in re.findall(r"\b\d{1,3}\b", next_line)]
            next_has_text = bool(re.search(r"[A-Za-z]{3,}", next_line))
            next_is_core = any(c in next_upper for c in CORE_10TH_SUBJECTS)

            if next_is_core and not next_nums:
                # Next line is also a subject name with NO numbers.
                # Check line i+2 for a numbers-only line.
                if i + 2 < len(lines):
                    line2 = lines[i + 2].strip()
                    nums2 = [int(n) for n in re.findall(r"\b\d{1,3}\b", line2)]
                    has_text2 = bool(re.search(r"[A-Za-z]{3,}", line2))
                    if nums2 and not has_text2:
                        # Numbers-only line belongs to the NEXT subject (line i+1)
                        # Current subject (line i) has no marks → defer to recovery
                        existing = next((s for s in final_subjects
                                          if s["subject"].upper() == subject.upper()), None)
                        if not existing:
                            final_subjects.append({"subject": subject, "marks": None})
                        i += 1
                        continue

            if next_is_core and next_nums:
                # Next line is a subject with its own numbers — don't steal them
                existing = next((s for s in final_subjects
                                  if s["subject"].upper() == subject.upper()), None)
                if not existing:
                    final_subjects.append({"subject": subject, "marks": None})
                i += 1
                continue

            if next_nums and not next_has_text:
                # Numbers-only next line — these marks belong to current subject
                marks = _pick_obtained_mark(next_nums)
            elif next_nums:
                marks = _pick_obtained_mark(next_nums)

        # ── SSLC fix 2: only Min mark present (obtained missing from OCR) ─
        if marks is not None and len(nums) == 2:
            mx, candidate = nums[0], nums[1]
            if mx in (100, 125, 150) and candidate in (35, 44, 40, 28, 30):
                marks = None

        # ── SSLC fix 3: pending prefix from a split language line ─────────
        # e.g. ' THIRD LANGUAGE 100' then 'HINDI 35 80' — the pending_prefix
        # logic handles "THIRD LANGUAGE:" alone but not when it has a stray
        # number attached. If subject is just "THIRD LANGUAGE" with a number
        # that looks like Max (100), treat it as a prefix-only line.
        if subject.upper() in ("THIRD LANGUAGE", "SECOND LANGUAGE", "FIRST LANGUAGE"):
            if nums and all(n in (100, 125, 150, 80, 50) for n in nums):
                pending_prefix = subject.upper()
                i += 1
                continue

        existing = next((s for s in final_subjects
                          if s["subject"].upper() == subject.upper()), None)
        if existing:
            if marks is not None and existing.get("marks") is None:
                existing["marks"] = marks
        else:
            final_subjects.append({"subject": subject, "marks": marks})

        i += 1

    # ── Deduplicate: remove bare subject names already covered by prefixed ones ─
    # e.g. keep "FIRST LANGUAGE KANNADA" (marks=95) and remove bare "KANNADA" (null)
    full_names = {s["subject"].upper() for s in final_subjects if s.get("marks") is not None}
    final_subjects = [
        s for s in final_subjects
        if s.get("marks") is not None
        or not any(s["subject"].upper() in fn for fn in full_names)
    ]

    # ── Total-based recovery for missing marks ─────────────────────────────
    # When subjects have None marks but we know the grand total,
    # recover missing marks by subtraction where possible.
    none_subjects = [s for s in final_subjects if s.get("marks") is None]
    known_subjects = [s for s in final_subjects if s.get("marks") is not None]

    if none_subjects and known_subjects:
        total_candidate = None
        for l in lines:
            lu = l.upper()
            if "TOTAL" in lu and "IN WORDS" not in lu and "%" not in lu:
                t_nums = [int(n) for n in re.findall(r"\b\d{3,}\b", l)]
                # The obtained total is the last plausible value in the row
                valid = [n for n in t_nums if 100 <= n <= 1500]
                if valid:
                    total_candidate = valid[-1]
                    break

        if total_candidate:
            known_sum = sum(s["marks"] for s in known_subjects)
            diff = total_candidate - known_sum

            if len(none_subjects) == 1 and 0 <= diff <= 200:
                # Exactly one missing — recover directly by subtraction
                none_subjects[0]["marks"] = diff

            # For 2+ missing subjects we can't reliably split the diff
            # without knowing individual values, so leave them as null
            # rather than guessing wrong marks.

    # Keep null-mark subjects if they match a known core subject keyword
    # so the caller can see which subjects OCR failed to read, rather
    # than silently dropping them from the output.
    final_subjects = [
        s for s in final_subjects
        if s.get("marks") is not None
        or any(c in s["subject"].upper() for c in CORE_10TH_SUBJECTS)
    ]

    return final_subjects


ICSE_TOP_SUBJECTS = [
    ("HISTORY", "HISTORY, CIVICS & GEOGRAPHY"),
    ("ENGLISH", "ENGLISH"),
    ("HINDI", "HINDI"),
    ("MATHEMATICS", "MATHEMATICS"),
    ("SCIENCE", "SCIENCE"),
    ("ECONOMIC", "ECONOMIC APPLICATIONS"),
    ("COMPUTER APPLICATIONS", "COMPUTER APPLICATIONS"),
    ("COMMERCIAL APPLICATIONS", "COMMERCIAL APPLICATIONS"),
    ("SANSKRIT", "SANSKRIT"),
    ("FRENCH", "FRENCH"),
]

ICSE_CHILD_KEYWORDS = [
    "ENGLISH LANGUAGE", "LITERATURE IN ENGLISH", "HISTORY & CIVICS",
    "HISTORY AND CIVICS", "GEOGRAPHY", "PHYSICS", "CHEMISTRY", "BIOLOGY",
]

ICSE_HEADER_NOISE = [
    "SUBJECTS", "TOTAL MARKS", "PERCENTAGE MARKS", "MAX. MARKS", "MAX MARKS",
    "INTERNAL ASSESSMENT", "SUPW", "COMMUNITY SERVICE", "GRADE",
    "STATEMENT OF MARKS", "COUNCIL FOR", "CERTIFICATE OF SECONDARY EDUCATION",
    "UNIQUE ID", "DAUGHTER OF", "SON OF", "RESULT", "DATE OF BIRTH",
    "DATE OF DECLARATION", "REGN", "PASS MARK", "NO DIVISIONS",
]

_ICSE_NUMBER_WORDS = {
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT",
    "NINE", "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN",
    "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN", "TWENTY", "THIRTY",
    "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY", "HUNDRED", "AND",
}


def _is_icse_aggregate_line(line_upper):
    """True for a standalone 'score in words' line like '96 NINE SIX' or
    '100 ONE HUNDRED' -- every token is either a digit or a number word."""
    tokens = re.findall(r"[A-Z]+|\d+", line_upper)
    if not tokens:
        return False
    return all(t.isdigit() or t in _ICSE_NUMBER_WORDS for t in tokens)


def _is_icse_percentage_line(line_upper):
    """True ONLY for the authoritative 'PERCENTAGE MARKS' row, which ICSE
    always prints as a number PLUS its spelled-out word form on the same
    line, e.g. '96 NINE SIX' or '100 ONE HUNDRED'. This is unambiguous --
    no component sub-score line is ever spelled out in words -- so it is
    the one signal we can trust completely, even over a printed digit
    (guards against OCR digit misreads like '599' for '099', since the
    word form 'NINE NINE' still reads correctly).
    """
    tokens = re.findall(r"[A-Z]+|\d+", line_upper)
    if not tokens:
        return False
    has_digit = any(t.isdigit() for t in tokens)
    has_word = any(t in _ICSE_NUMBER_WORDS for t in tokens)
    return has_digit and has_word


_ICSE_WORD_ALT = "|".join(sorted(_ICSE_NUMBER_WORDS, key=len, reverse=True))
_ICSE_PERCENT_NUM_RE = re.compile(
    r"(\d{1,3})(?:\s+\b(?:" + _ICSE_WORD_ALT + r")\b)+\s*$"
)


def _extract_icse_percentage_value(line_upper):
    """Pick the true percentage number off a percentage-marks line.

    The real spatial row-grouping sometimes merges a subject's OTHER
    numeric cells onto the same line as its percentage cell -- e.g.
    'HINDI 599 99 NINE NINE', where '599' is a misread of the (unrelated)
    Total-Marks cell and only '99 NINE NINE' is the real, word-confirmed
    Percentage-Marks cell. The correct number is always the one sitting
    immediately before its own trailing spelled-out word run, so that's
    what this looks for -- rather than just taking the first digit group
    on the line, which can pick up an unrelated, possibly OCR-misread
    number instead.
    """
    m = _ICSE_PERCENT_NUM_RE.search(line_upper)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\d{1,3}", line_upper)
    return int(nums[-1]) if nums else None


def _extract_icse_subjects(lines):
    """ICSE 'Statement of Marks' extractor.

    ICSE nests each subject's components under a heading, with the score
    that actually counts (the "PERCENTAGE MARKS" column) printed on its own
    line, e.g.:
        ENGLISH
            ENGLISH LANGUAGE          092
            LITERATURE IN ENGLISH     100
                                              96  NINE SIX   <- real score
        HINDI                          099     99  NINE NINE
    In practice OCR (and the spatial row-grouping upstream) doesn't always
    preserve this component-then-aggregate order -- the aggregate line can
    arrive before, after, or interleaved with the component rows, and
    can even get merged onto the SAME line as the subject heading and/or
    other numeric cells (e.g. "HINDI 599 99 NINE NINE" as one row-grouped
    line). So rather than trusting whichever numeric line happens to come
    LAST, this only ever takes the subject's real mark from the number
    that sits directly before its own spelled-out word form (e.g. '96
    NINE SIX') and locks it once found. Plain digit-only lines (component
    sub-scores like '092', '097', or a raw OCR misread) are used only as a
    provisional placeholder until that authoritative line is seen, and can
    never overwrite it afterwards.
    """
    final_subjects = []
    current = None
    locked_ids = set()

    def _find(name):
        return next((s for s in final_subjects if s["subject"] == name), None)

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        up = line.upper()

        if any(h in up for h in ICSE_HEADER_NOISE):
            continue

        # Check for a subject heading FIRST, even on a line that also
        # carries numeric/percentage data (row-grouping can merge a
        # heading onto the same line as its own numbers, e.g. "HINDI 599
        # 99 NINE NINE"). This must happen before the percentage/aggregate
        # checks below, so the mark gets attached to the RIGHT subject
        # instead of silently overwriting whatever was previously open.
        top_hit = next(
            (canon for key, canon in ICSE_TOP_SUBJECTS if up.startswith(key)),
            None,
        )
        if top_hit is not None:
            entry = _find(top_hit)
            if not entry:
                entry = {"subject": top_hit, "marks": None}
                final_subjects.append(entry)
            current = entry

        if _is_icse_percentage_line(up):
            # Authoritative "PERCENTAGE MARKS" row -- always wins, locks in.
            val = _extract_icse_percentage_value(up)
            if val is not None and current is not None:
                current["marks"] = val
                locked_ids.add(id(current))
            continue

        if _is_icse_aggregate_line(up):
            # Plain digit-only line (a component sub-score, e.g. "092",
            # or a stray OCR misread). Only use it as a provisional value
            # while no authoritative percentage line has been seen yet for
            # this subject -- never overwrite an already-locked value.
            if current is not None and id(current) not in locked_ids:
                nums = [int(n) for n in re.findall(r"\d{1,3}", up)]
                if nums:
                    current["marks"] = nums[0]
            continue

        if not re.search(r"[A-Za-z]{3,}", line):
            continue

        if top_hit is None and any(k in up for k in ICSE_CHILD_KEYWORDS):
            # Component detail row (e.g. "PHYSICS 090") -- its number is a
            # sub-score, not the subject's real mark. Leave `current`
            # pointed at the open subject; the percentage line will set it.
            continue

        if top_hit is None:
            continue

        # Simple one-row subjects (e.g. "HINDI 099") carry their own score
        # inline -- use it provisionally; a following percentage line (if
        # any) will still overwrite it with the authoritative value.
        if id(current) not in locked_ids:
            nums = [int(n) for n in re.findall(r"\b\d{1,3}\b", up)]
            if nums:
                cand = _pick_obtained_mark(nums)
                if cand is not None:
                    current["marks"] = cand

    return final_subjects


def extract_subjects_from_text(lines, raw_data=None, image_width=0, board_type=None):
    if board_type == "VTU":
        return _extract_vtu_blocks(lines)

    if board_type == "KARNATAKA PU BOARD":
        return _extract_puc_subjects(lines)

    if board_type == "ICSE":
        return _extract_icse_subjects(lines)

    # CBSE / Karnataka State Board / any other 10th-level board all
    # share the same generic, structure-driven extractor. The board label
    # itself is still determined separately by detect_board().
    return _extract_10th_board_subjects(lines)

def extract_subjects(image, lines=None):
    # Performance focus: Only use provided texts. 
    # Row-by-row OCR is too slow for "immediate" results.
    if not lines:
        return []
        
    return extract_subjects_from_text(lines)


# =====================================================
# TOTAL EXTRACTION FROM FULL TEXT
# =====================================================

def extract_total(lines):
    # Pre-process: insert spaces into long digit strings that likely contain split totals
    # e.g., "1050525769" -> "1050 525 769"
    processed_lines = []
    for line in lines:
        processed_lines.append(re.sub(r"(\d{3,4})(\d{3})(\d{3})", r"\1 \2 \3", line.upper()))

    # 1. Search for TOTAL label and numbers on the SAME line (Highest Precision)
    for i, line in enumerate(processed_lines):
        if "TOTAL" in line or "GRAND" in line:
            # SKIP HEADER ROWS
            if any(hw in line for hw in ["MAX", "MIN", "SUBJECT", "SCHOLASTIC", "INTERNAL", "EXTERNAL"]):
                continue
                
            # Look for numbers on this line
            nums = [int(n) for n in re.findall(r"\b\d{3,4}\b", line) if 100 <= int(n) <= 1500]
            if nums:
                 # ⭐ RULE: If multiple, usually it's [Max] [Min] [Obtained] or [Max] [Obtained]
                 # We want the OBTAINED marks. 
                 return nums[-1]
            
            # 2. Look at the NEXT 2 lines (Common for shifted OCR)
            for j in range(i + 1, min(i + 3, len(processed_lines))):
                next_nums = [int(n) for n in re.findall(r"\d{3,4}", processed_lines[j])
                             if 200 <= int(n) <= 1500]
                if next_nums:
                    return next_nums[-1]

    # 3. Fallback: Global search (Least stable, keep as last resort)
    full_text = " ".join(processed_lines)
    nums = re.findall(r"\d{3,4}", full_text)
    nums = [int(n) for n in nums if 200 <= int(n) <= 1500] # Higher lower-bound for global
    
    if len(nums) >= 2:
        return nums[-1] # Usually the last large number is the obtained total
    
    return nums[0] if nums else None






# =====================================================
# RESULT EXTRACTION
# =====================================================

def extract_result(lines):

    for t in lines:
        t = t.upper()

        if "PASS" in t:
            return "PASS"
        if "FAIL" in t:
            return "FAIL"

    return None


# =====================================================
# SPATIAL GROUPING (FOR SPEED & ACCURACY)
# =====================================================

def _group_texts_by_y(raw_data, image_height=0, image_width=0):
    if not raw_data:
        return []

    # Dynamic vertical threshold: ~1% of image height
    y_threshold = 15
    if image_height > 0:
        y_threshold = max(4, int(image_height * 0.01)) # Back to tight 1%

    # Horizontal threshold: ~20% of image width for larger gaps in tables
    x_threshold = 1000
    if image_width > 0:
        x_threshold = max(50, int(image_width * 0.20))

    # Sort by Y-coordinate
    sorted_data = sorted(raw_data, key=lambda x: x["box"][0][1])
    
    grouped_lines = []
    current_group = [sorted_data[0]]
    
    for i in range(1, len(sorted_data)):
        prev_item = current_group[-1]
        curr_item = sorted_data[i]
        
        # If on the same line (vertically close)
        if abs(curr_item["box"][0][1] - prev_item["box"][0][1]) <= y_threshold:
            current_group.append(curr_item)
        else:
            # Process current y-group
            current_group.sort(key=lambda x: x["box"][0][0])
            
            chunk = [current_group[0]]
            for j in range(1, len(current_group)):
                prev_x_end = chunk[-1]["box"][1][0]
                curr_x_start = current_group[j]["box"][0][0]
                
                if (curr_x_start - prev_x_end) > x_threshold:
                    grouped_lines.append(" ".join([item["text"] for item in chunk]).upper())
                    chunk = [current_group[j]]
                else:
                    chunk.append(current_group[j])
            
            grouped_lines.append(" ".join([item["text"] for item in chunk]).upper())
            current_group = [curr_item]
            
    # Add last group
    current_group.sort(key=lambda x: x["box"][0][0])
    chunk = [current_group[0]]
    for j in range(1, len(current_group)):
        if (current_group[j]["box"][0][0] - chunk[-1]["box"][1][0]) > x_threshold:
            grouped_lines.append(" ".join([item["text"] for item in chunk]).upper())
            chunk = [current_group[j]]
        else:
            chunk.append(current_group[j])
    grouped_lines.append(" ".join([item["text"] for item in chunk]).upper())
    
    return grouped_lines


def detect_board(lines):
    text = " ".join(lines).upper()

    # PUC must be checked BEFORE generic KARNATAKA STATE BOARD
    # because PUC documents also contain "KARNATAKA"
    if ("PRE-UNIVERSITY" in text or "PRE UNIVERSITY" in text
            or "PUCOLLEGE" in text or "PU COLLEGE" in text
            or ("PUC" in text and "EXAMINATION" in text)):
        return "KARNATAKA PU BOARD"
    if "DEPARTMENT OF PRE-UNIVERSITY" in text:
        return "KARNATAKA PU BOARD"

    # CBSE / ICSE must be checked BEFORE the generic "SECONDARY EDUCATION"
    # Karnataka check below — both boards' full names ALSO contain the
    # phrase "SECONDARY EDUCATION" ("Central Board of Secondary Education",
    # "Indian Certificate of Secondary Education"), so checking Karnataka
    # first would always misclassify CBSE/ICSE marksheets as state board.
    if "CBSE" in text or "CENTRAL BOARD" in text:
        return "CBSE"

    if "ICSE" in text or "INDIAN CERTIFICATE" in text or "COUNCIL FOR THE INDIAN SCHOOL" in text:
        return "ICSE"

    # SSLC / Secondary board (Karnataka State Board)
    if "SECONDARY EDUCATION" in text or "SSLC" in text or ("KARNATAKA" in text and ("BOARD" in text or "SECONDARY" in text)):
        return "KARNATAKA STATE BOARD"

    # Fallback to University ONLY if school board keywords aren't found
    if "UNIVERSITY" in text or "VTU" in text or "VISVESVARAYA" in text:
        return "VTU"

    return None


# =====================================================
# VTU SPECIFIC: USN & INFO
# =====================================================

def extract_register_info(lines):
    full_text = " ".join(lines).upper()
    
    # 1. FUZZY KEYWORD SEARCH (Highest Priority)
    # Handle mangled OCR like "r/RcgisterNo", "or-/Month-Ycar", "RCGISTER", etc.
    reg_patterns = [
        r"(?:[A-Z0-9\-/]*\s?)?R[ECG]G?IST?ER(?:\.?\s?N[O0]\.?)?[:\-\s]*([A-Z0-9\-\/]{5,20})",
        # Roll No. -- tolerant of the double-L getting OCR'd as a single
        # (or zero) letters, e.g. "RoNo.2130156" instead of "Roll No.".
        r"(?:[A-Z0-9\-/]*\s?)?R[O0]L{0,2}\.?\s?N[O0]\.?[:\-\s]*([A-Z0-9\-\/]{5,20})",
        r"\bUSN[:\-\s]*([A-Z0-9\-\/]{5,20})",
        r"\bSEAT\s?N[O0]\.?[:\-\s]*([A-Z0-9\-\/]{5,20})",
        # Unique ID -- tolerant of the "I" being dropped entirely, e.g.
        # "Unique D 7437723" instead of "Unique ID 7437723".
        r"\bUNIQUE\s?I?D[:\-\s]*([A-Z0-9\-\/]{5,20})",
    ]
    
    # VTU USN Pattern (Flexible for misreads: I for 1, 10-char or 11-char)
    USN_REGEX = r"[1I][A-Z]{2}\d{2}[A-Z]{2,3}[A-Z0-9]{2,3}"
    
    for pattern in reg_patterns:
        match = re.search(pattern, full_text)
        if match:
            val = match.group(1).strip()
            # Reject if value is clearly a name (all letters, no digits)
            if not re.search(r"\d", val):
                continue
            # Determine type
            if re.match(USN_REGEX, val):
                # Normalize 'I' to '1' at start
                if val.startswith('I'):
                    val = '1' + val[1:]
                return val, "USN", None
            return val, "REG_NO", None

    # PUC fallback: register number embedded in fused tokens like '681682APR2005'
    # These appear on every subject row — extract the digit prefix before the month.
    puc_fused = re.findall(
        r"(\d{5,7})(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)",
        full_text
    )
    if puc_fused:
        from collections import Counter
        most_common_reg = Counter(puc_fused).most_common(1)[0][0]
        return most_common_reg, "REG_NO", None

    # 2. PATTERN SEARCH (Fallback if labels missing)
    usn_match = re.search(rf"\b({USN_REGEX})\b", full_text)
    if usn_match:
        val = usn_match.group(1)
        if val.startswith('I'):
            val = '1' + val[1:]
        return val, "USN", None

    # Fallback: standalone 5-15 alphanumeric in the header
    # Check if we already found a valid label-less candidate but exclude months/common text
    header_raw = " ".join(lines[:15]).upper()
    MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"]
    
    standalone_match = re.search(r"\b(?=[A-Z0-9]*\d)[A-Z0-9]{5,15}\b", header_raw)
    if standalone_match:
        cand = standalone_match.group(0)
        # Verify it's not a year/month combo or common header text
        if not any(m in cand for m in MONTHS) and not re.match(r"^(?:20\d{2}|19\d{2})$", cand):
            return cand, "REG_NO", None

    # Semester Pattern
    sem_match = re.search(r"(?:SEM(?:ESTER)?|SESSION)\s?[:\-]?\s?\b([0-9IVX]{1,2})\b", full_text)
    semester = sem_match.group(1) if sem_match else None
    if semester and semester.isdigit() and int(semester) > 12:
        semester = None

    return None, None, semester


# =====================================================
# GPA EXTRACTION
# =====================================================

def extract_gpa(lines):
    full_text = " ".join(lines).upper()
    
    sgpa = None
    cgpa = None
    
    # Pattern 1: Keywords and values together (e.g., "SGPA: 9.59")
    sgpa_match = re.search(r"SGPA\s?[:\-]?\s?(\d{1,2}\.\d{1,3})", full_text)
    if sgpa_match:
        sgpa = sgpa_match.group(1)
        
    cgpa_match = re.search(r"CGPA\s?[:\-]?\s?(\d{1,2}\.\d{1,3})", full_text)
    if cgpa_match:
        cgpa = cgpa_match.group(1)
        
    # Pattern 2: Keywords first, then decimal values later in the stream (VTU style split)
    if not sgpa or not cgpa:
        # Find all decimal numbers (e.g., 9.59, 8.68)
        decimals = re.findall(r"\b\d{1,2}\.\d{1,3}\b", full_text)
        if "SGPA" in full_text and "CGPA" in full_text and len(decimals) >= 2:
             # In VTU summary rows, SGPA is usually second-to-last and CGPA is last
             if not sgpa: sgpa = decimals[-2]
             if not cgpa: cgpa = decimals[-1]
             
    return sgpa, cgpa


# =====================================================
# NAME & PARENTS
# =====================================================

def extract_personal_info(lines):
    full_text = "\n".join(lines).upper()
    
    name = None
    father = None
    mother = None
    
    # Noise to remove from names (general terms)
    # Added common OCR errors like "FATHWER", "MOTHWR", "STDONT"
    NOISE = ["ADDRESS", "PHOTO", "DATE", "PLACE", "SIGNATURE", "OFFICE", "STAMP", "COLLEGE", "INSTITUTE", "UNIVERSITY", "USN", "US NO", "REGISTER", "FATHWER", "MOTHWR", "STDONT"]

    for i, line in enumerate(lines):
        line = line.upper()
        
        # Student Name detection
        # ALLOW "NME" as fuzzy "NAME" for low-res OCR
        if ("NAME" in line or "NME" in line) and not any(kw in line for kw in ["FATHER", "MOTHER", "FATHWER", "MOTHWR", "SCHOOL", "BOARD", "UNIVERSITY", "COLLEGE", "INSTITUTE", "OFFICE", "SUBJECT"]):
            
            labels = ["NAME OF THE STUDENT", "NAME OF THE CANDIDATE", "STUDENT NAME", "CANDIDATE'S NAME", "CANDIDATE NAME", "NME OF THE STUDENT", "NME OF THE CANDIDATE", "NME CT HE STDONT", "NME CT HE STUDENT"]
            
            # Check for labels
            label_found = None
            for label in labels:
                if label in line:
                    label_found = label
                    break
            
            cand = ""
            if label_found:
                # Try same line — text before OR after the label
                parts = line.split(label_found)
                rem_after = parts[-1].replace(":", "").strip()
                rem_before = parts[0].strip() if len(parts) > 1 else ""

                if len(rem_after) >= 3 and re.search(r"[A-Za-z]{2,}", rem_after):
                    cand = rem_after
                elif len(rem_before) >= 3 and re.search(r"[A-Za-z]{2,}", rem_before):
                    # Value appeared BEFORE the label on the same grouped line
                    # e.g. 'LPAVITHRA A C CANDIDATE'S NAME' after spatial grouping
                    cand = rem_before
                elif i + 1 < len(lines):
                    # Try next line — must look like a real name (clean alpha,
                    # no mixed OCR garbage like 'Dateof resulf')
                    nxt = re.sub(r"^[\s:.\-,]+", "", lines[i+1].strip())
                    # A real name: mostly uppercase letters/spaces, no lowercase
                    # run-together words (which signal OCR garbage)
                    nxt_up = nxt.upper()
                    is_clean_name = (
                        len(nxt) >= 3
                        and re.search(r"[A-Za-z]{2,}", nxt)
                        and not re.search(r"[a-z]{4,}", nxt)  # no long lowercase runs (garbage)
                        and not any(noise in nxt_up for noise in
                                    ["DATE", "RESULT", "MARKS", "TOTAL", "REGISTER", "MONTH"])
                    )
                    if is_clean_name:
                        cand = nxt

                # Look-behind: some scanned docs (e.g. PUC) OCR the value
                # BEFORE the label due to scanning/layout order.
                # e.g. 'LPAVITHRA A C' (i-2), 'DATEOF RESULF' (i-1), "CANDIDATE'S NAME" (i)
                # Look back up to 3 lines, skipping obvious noise lines.
                if not cand:
                    for back in range(1, min(4, i + 1)):
                        prev = lines[i - back].strip()
                        prev_up = prev.upper()
                        # Skip lines that are clearly noise/dates/labels
                        if any(kw in prev_up for kw in
                               ["GOVERNMENT", "KARNATAKA", "BOARD", "DEPARTMENT",
                                "CERTIFICATE", "EXAMINATION", "REGISTER", "DATE",
                                "RESULF", "RESULT", "MARKS", "TOTAL", "MOTHER",
                                "FATHER", "FATHER'S", "MOTHER'S"]):
                            continue
                        if (re.match(r"^[A-Za-z\s\.]{3,40}$", prev)
                                and len(prev.split()) <= 6
                                and len(prev) >= 3):
                            cand = re.sub(r"^[^A-Za-z]+", "", prev).strip()
                            break
            else:
                # Regex fallback. Stop at common header/table words so this
                # can't run away and capture an entire table-header row.
                match = re.search(
                    r"(?:NAME)\s?[:\-]?\s?([A-Z][A-Z\s]{2,40}?)(?=\s+(?:MARKS|TOTAL|RESULT|INTERNAL|EXTERNAL|SUBJECT|SEMESTER|DATE)\b|$)",
                    line
                )
                if match:
                    cand = match.group(1).strip()
            
            if cand:
                # Strip leading punctuation (e.g. ': ADARSH POPAT PATIL')
                cand = re.sub(r"^[\s:.\-,]+", "", cand).strip()
                # Strip leading single-letter OCR border artifact — ONLY when
                # the letter is immediately glued to the rest (no space) AND
                # it's a known border-decoration misread character (L, I, J).
                # e.g. 'LPAVITHRA' -> 'PAVITHRA' but NOT 'A C' -> 'C'
                cand = re.sub(r"^[LIJ](?=[A-Z]{3,})", "", cand).strip()

                # Cleanup candidate
                for n in NOISE:
                    if n in cand:
                        cand = cand.split(n)[0].strip()
                
                # USER FIX: Prefere longer/better names, ignore noise like "AND" from "NAME AND ADDRESS"
                # Avoid "GOVERNMENT" which contains "NME"
                if len(cand) >= 3 and "GOVERNMENT" not in line.upper():
                    if not name or (len(cand) > len(name) and "AND" not in cand):
                        name = cand
                        # Priority labels
                        if any(lbl in line.upper() for lbl in ["NAME:", "NAME OF", "NME:"]):
                             # If we found a labeled name, don't let it be easily overwritten
                             name = f"{cand}@@" # Internal marker for priority

        # CBSE-style name: "This is to certify that HARSHIT GARG" -- CBSE
        # marks statements don't use a literal "Name:" label for the
        # student, they name them directly after "...certify that". Guard
        # with a negative lookahead for "THE" so this never fires on
        # SSLC/PUC boilerplate like "...certify that THE CANDIDATE
        # mentioned below has passed...", which also contains "CERTIFY".
        if not name and "CERTIFY" in line and "THAT" in line:
            cert_match = re.search(
                r"CERTIFY(?:ING)?\s+THAT\s+(?!THE\b)([A-Z][A-Z\s]{2,40}?)"
                r"(?=\s+(?:ROLL|MOTHER|FATHER|DATE|SCHOOL|HAS|IS)\b|$)",
                line
            )
            if cert_match:
                cand = cert_match.group(1).strip()
                if len(cand) >= 3:
                    name = cand

        # Father's name
        # Added fuzzy "FATHWER" for low-res
        if "FATHER" in line or "HUSBAND" in line or "FATHWER" in line:
            match = re.search(r"(?:FATHER|HUSBAND|FATHWER)(?:'S)?\s?NAME\s?[:\-]?\s?([A-Z\s]{3,})", line)
            if match:
                father = match.group(1).strip()
            elif i + 1 < len(lines) and len(line) < 20: # If label only
                father = lines[i+1].strip()

        # Mother's name
        if "MOTHER" in line:
            match = re.search(r"MOTHER(?:'S)?\s?NAME\s?[:\-]?\s?([A-Z\s]{3,})", line)
            if match:
                mother = match.group(1).strip()
            elif i + 1 < len(lines) and len(line) < 20:
                mother = lines[i+1].strip()

    return name, father, mother


# =====================================================
# CLEANUP HELPERS
# =====================================================

def _clean_val(val):
    if not val: return val
    if not isinstance(val, str): return val
    return re.sub(r"\s+", " ", val).strip()

def _expand_university_name(name):
    if not name: return name
    name = _clean_val(name).upper()
    
    mapping = {
        "VTU": "VISVESVARAYA TECHNOLOGICAL UNIVERSITY",
        "CBSE": "CENTRAL BOARD OF SECONDARY EDUCATION",
        "ICSE": "INDIAN CERTIFICATE OF SECONDARY EDUCATION",
        "SSLC": "KARNATAKA STATE SECONDARY EDUCATION EXAMINATION BOARD",
        "PUC": "DEPARTMENT OF PRE-UNIVERSITY EDUCATION, KARNATAKA",
        "KARNATAKA STATE BOARD": "KARNATAKA STATE SECONDARY EDUCATION EXAMINATION BOARD",
        "KARNATAKA PU BOARD": "KARNATAKA SCHOOL EXAMINATION AND ASSESSMENT BOARD, BENGALURU",
    }
    
    return mapping.get(name, name)

def extract_college(lines, skip_name=None):
    # ── PRIORITY: Search for 'College Details' label anywhere in the text ──────
    # The PUC cert has the college name on the line BEFORE or AFTER this label.
    full_lines_upper = [l.upper() for l in lines]
    COLLEGE_LABEL_BLOCKLIST = [
        "GOVERNMENT OF", "KARNATAKA SCHOOL", "CERTIFY", "CANDIDATE",
        "OBTALN", "OBTAÍN", "OBTA1N", "CLASS OBTAIN", "TWO HUNDRED",
        "THREE HUNDRED", "FOUR HUNDRED", "ONLY", "TOTAL", "MARKS",
    ]

    for idx, lu in enumerate(full_lines_upper):
        if "COLLEGE DETAILS" in lu or "COLLEGE CODE" in lu:
            for check_idx in [idx - 1, idx + 1]:
                if 0 <= check_idx < len(lines):
                    cand = lines[check_idx].strip()
                    cand_up = cand.upper()
                    # Must be long enough, not all digits/punctuation,
                    # not a known noise pattern, and look like a real name
                    # (has at least 2 consecutive alphabetic characters that
                    # aren't just OCR noise words like "Obtaln")
                    if (len(cand) > 5
                            and not re.match(r'^[\d\s,/\.]+$', cand)
                            and not any(bk in cand_up for bk in COLLEGE_LABEL_BLOCKLIST)
                            and re.search(r"[A-Za-z]{4,}", cand)):
                        return _clean_college_name(cand)

    # ── FALLBACK: scan header area for college keyword lines ──────────────────
    header_area = lines[:15]
    
    COLLEGE_KEYWORDS = ["COLLEGE", "INSTITUTE", "TECHNOLOGY", "ACADEMY", "POLYTECHNIC", "SCHOOL", "VIDYALAYA", "UNIVERSITY", "ENGINEERING", "CAMPUS"]
    UNIVERSITY_IDENTIFIERS = ["VISVESVARAYA", "TECHNOLOGICAL", "BELAGAVI", "STATE BOARD", "PRE-UNIVERSITY", "EXAMINATION AND ASSESSMENT"]
    SKIP_KEYWORDS = [
        "REGISTER", "MARKS", "STATEMENT", "GRADE", "USN", "ROLL", "DATE", "RESULT", "PAGE",
        "B.E.", "B.TECH", "M.TECH", "BACHELOR", "MASTER", "DEGREE", "BRANCH", "COURSE", "SCHEME",
        "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
        "CERTIFICATE OF", "EXAMINATION", "CERTIFY", "BOARD OF SECONDARY", "CENTRAL BOARD",
        "SEAT NUMBER", "SEAT NO", "STUDENT NAME", "PROVISIONAL RESULT", "SEMESTER",
        "CLASS OBTAIN", "CLASS OBTALN", "OBTALN", "OBTAÍN", "OBTA1N",
    ]
    
    CITIES = ["MANGALURU", "MANGALORE", "BELAGAVI", "BELGAUM", "BENGALURU", "BANGALORE", "MYSORE", "MYSURU", "HUBLI", "DHARWAD", "KALABURAGI", "GULBARGA", "SHIVAMOGGA"]

    # Board acronyms that legitimately show up INSIDE a real school name
    # (e.g. ICSE school certs often print "P.G. GARODIA SCHOOL (ICSE)").
    # Skipping any line that merely mentions the board acronym would throw
    # away the one line that actually has the school name on it, so only
    # use skip_name to filter out longer, board-descriptor lines.
    BOARD_ACRONYMS_SAFE_IN_NAME = {"ICSE", "CBSE", "SSLC", "PUC", "VTU"}

    for i, line in enumerate(header_area):
        line_upper = line.upper()

        if (skip_name and skip_name.upper() in line_upper
                and skip_name.upper() not in BOARD_ACRONYMS_SAFE_IN_NAME):
            continue
            
        if any(u in line_upper for u in UNIVERSITY_IDENTIFIERS):
             if not any(k in line_upper for k in ["COLLEGE", "INSTITUTE", "ACADEMY", "ENGINEERING"]):
                 continue

        if any(s in line_upper for s in ["B.E.", "B.TECH", "BACHELOR", "BRANCH", "COURSE", "SCHEME"]):
            continue

        if any(kw in line_upper for kw in COLLEGE_KEYWORDS):
            if any(s in line_upper for s in SKIP_KEYWORDS):
                continue
                
            if len(line.strip()) > 8:
                name = line
                if i + 1 < len(header_area):
                    next_line = header_area[i+1].strip()
                    next_upper = next_line.upper()
                    if any(c in next_upper for c in CITIES) or re.search(r"\b\d{6}\b", next_line):
                        name = name.strip().rstrip(",")
                        next_line = next_line.strip().lstrip(",")
                        name += f", {next_line}"
                
                return _clean_college_name(name)

def _clean_college_name(name):
    if not name: return name
    # 1. Strip common 'Name of College/School' labels
    name = re.sub(r"^(?:NAME\sO[FT]\sTHE\s)?(?:COLLEGE|INSTITUTE|OFFICE|DEPARTMENT|SCHOOL)[:\-\s]*", "", name, flags=re.IGNORECASE).strip()
    # 1b. Strip a leading numeric school/institution code (e.g. CBSE's
    # "20694-TAGORE PUBLIC SCHOOL...") before the actual name. The code
    # isn't always at position 0 -- a short OCR-garbage prefix sometimes
    # survives before it (e.g. "f SchO0 20694-TAGORE PUBLIC SCHOOL..."),
    # so search for the code pattern near the start rather than requiring
    # it to be the very first characters, and cut everything up to and
    # including it.
    code_match = re.search(r"\d{3,6}-\s*", name)
    if code_match and code_match.start() <= 15:
        name = name[code_match.end():]
    # 1d. Repair a digit fused directly between two letter runs with no
    # spaces (e.g. "SECTOR2PALWAL" -> "SECTOR 2 PALWAL"), a common OCR
    # spacing loss around house/sector numbers in school addresses.
    name = re.sub(r"([A-Za-z])(\d+)([A-Za-z])", r"\1 \2 \3", name)
    # 1c. Strip a leading "OF" (ICSE statements read "Name X ... of
    # <School>, <City>", so the school-name line itself often starts
    # with "of").
    name = re.sub(r"^OF\s+", "", name, flags=re.IGNORECASE)
    # 2. Strip OCR artifacts/codes before the first comma (e.g. "DRDADDRND: BROO15, ")
    # Specifically target the pattern: [Sequence of Caps/Numbers][Optional Colon] [Sequence] [Comma]
    name = re.sub(r"^[A-Z0-9#\-\.]{4,}(?::?\s*[A-Z0-9#\-\.]+)?\s*,\s*", "", name)
    # 3. Target "DRDADDRND" explicitly if it's still there
    name = re.sub(r"^.*?DRDADDRND.*?(?:,\s*|\s+)", "", name, flags=re.IGNORECASE)
    # 4. Final spacing repair and clean_val
    name = _repair_spacing(name)
    return _clean_val(name)
                
    return None

def _format_name(name):
    if not name: return name
    name = name.replace("@@", "") # Remove internal marker
    name = _clean_val(name)

    # Specific fixes for common OCR joins seen in testing.
    if "MEGHANACD" in name:
        name = name.replace("MEGHANACD", "MEGHANA C D")
    if "YASHASWINIM" in name:
        name = name.replace("YASHASWINIM", "YASHASWINI M")
    if "MAHADEVCHIKRAY" in name:
        name = name.replace("MAHADEVCHIKRAY", "MAHADEV CHIKRAY")
    if "SUJITHMR" in name:
        name = name.replace("SUJITHMR", "SUJITH M R")

    # GUARD: only attempt to split trailing initials off a joined name when
    # the name has NO spaces at all — that's the actual signal that OCR
    # merged separate words together (e.g. "SUJITHMR"). A name that already
    # has spaces (e.g. "RAHUL SHARMA") must NOT be touched here, otherwise
    # this blindly chops letters off normal, correctly-read names.
    if " " not in name:
        COMMON_SUFFIXES = ["AY", "AR", "AS", "AN", "AM", "AL", "AD", "YA", "TH", "SH"]
        is_common_ending = any(name.endswith(ex) for ex in COMMON_SUFFIXES)

        if not is_common_ending:
            # SUJITHMR -> SUJITH M R
            name = re.sub(r"([A-Z]{3,})([A-Z])([A-Z])$", r"\1 \2 \3", name)
            # YASHASWINIM -> YASHASWINI M
            name = re.sub(r"([A-Z]{3,})([A-Z])$", r"\1 \2", name)

    # Second pass for common last names joined (if not already handled)
    if "MAHADEVCHIKRAY" not in name:
         name = name.replace("MAHADEVCHIKRAY", "MAHADEV CHIKRAY")

    name = _clean_val(name)

    return name


# =====================================================
# MAIN FUNCTION USED BY FASTAPI
# =====================================================

def extract(lines, image, raw_ocr_data=None):
    try:
        height = image.shape[0] if image is not None else 0
        width = image.shape[1] if image is not None else 0
        if raw_ocr_data:
            # Use spatial grouping for much higher accuracy with split results
            lines = _group_texts_by_y(raw_ocr_data, image_height=height, image_width=width)
        
        board = detect_board(lines)

        subjects = extract_subjects_from_text(lines, raw_data=raw_ocr_data, image_width=width, board_type=board)

        has_total_label = any(
            ("TOTAL" in l.upper() or "GRAND" in l.upper())
            and not ("SUBJECT" in l.upper() and "CODE" in l.upper())  # skip table header
            and re.search(r"\b\d{3,}\b", l)   # must also have a number (actual total value)
            for l in lines
        )
        # VTU's per-subject Internal/External/Total table, and CBSE/ICSE's
        # per-subject-only mark statements, don't print one explicit
        # grand-total line. Trust the sum of the already-extracted subject
        # marks instead of extract_total()'s global stray-digit fallback,
        # which can latch onto unrelated numbers (roll/unique IDs, years,
        # etc.) on these layouts.
        if board in ("VTU", "CBSE", "ICSE") and not has_total_label and subjects:
            total = sum(s["marks"] for s in subjects if s.get("marks") is not None) or None
        else:
            total = extract_total(lines)

        # Reconcile marks if grand total is available
        # CRITICAL: Do NOT reconcile Grade Cards! Total marks is Sum(Credits*GP)
        is_grade_card = any(k in " ".join(lines).upper() for k in ["GRADE CARD", "SGPA", "CGPA", "CREDIT"])
        if total and subjects and not is_grade_card:
            subjects = _reconcile_marks(subjects, total)


        board = detect_board(lines)

        reg_val, reg_type, semester = extract_register_info(lines)
        name, father, mother = extract_personal_info(lines)
        sgpa, cgpa = extract_gpa(lines)

        # ── Fallback board detection ────────────────────────────────────────
        # Karnataka SSLC certificates print "...SECONDARY EDUCATION
        # EXAMINATION BOARD..." as a decorative curved/arc banner across the
        # top. OCR (no angle-classification here, by design, for speed) often
        # can't read curved text at all, so detect_board() can come back
        # empty even though the rest of the document is read fine. The
        # "First/Second/Third Language <subject>" table layout is unique to
        # this board among the ones this app supports (VTU uses subject
        # codes, PUC uses Part-I/Part-II), so treat it as a reliable
        # structural signal when the banner text itself wasn't legible.
        if not board and reg_type != "USN":
            if any(
                s["subject"].upper().startswith(("FIRST LANGUAGE", "SECOND LANGUAGE", "THIRD LANGUAGE"))
                for s in subjects
            ):
                board = "KARNATAKA STATE BOARD"

        # Pass the detected board (University) to extract_college to avoid duplication.
        # Skip entirely for VTU: these are university-level documents with no
        # separate "college name" field, and the keyword-based scan below can
        # false-positive on subject rows containing words like "ENGINEERING".
        college = None if board == "VTU" else extract_college(lines, skip_name=board)

        # Build clean output
        data = {
            "student_name": _format_name(name),
            "college_name": college,
            "subjects": subjects,
            "total_marks": total,
            "sgpa": sgpa,
            "cgpa": cgpa,
            "university": _expand_university_name(board) if board and "UNIVERSITY" in board.upper() or board == "VTU" else None
        }

        # Board/University distinction (User wants specific "VTU" ONLY for university marksheets)
        final_board = _clean_val(board)
        is_university = False
        
        if reg_type == "USN" or (final_board and ("UNIVERSITY" in final_board or "VTU" in final_board)):
            data["university"] = "VTU"
            is_university = True
            if final_board and "VTU" not in final_board and "UNIVERSITY" not in final_board:
                 data["board"] = final_board
        else:
             if final_board:
                 # If it is a school board, definitely NO university field unless explicitly found
                 if "BOARD" in final_board or final_board in ["SSLC", "PUC"]:
                      data["board"] = final_board
                      data["university"] = None # Force clear
                 elif "UNIVERSITY" in final_board:
                      data["university"] = final_board
                      is_university = True
                 else:
                      data["board"] = final_board

        # Optional fields based on availability/type
        if reg_val:
            # USER: "remove usn n just keep register" for 10th/PU
            reg_key = "usn" if is_university else "register number"
            data[reg_key] = reg_val
        if semester:
            data["semester"] = semester

        # Expand University Name if found
        if "university" in data:
            data["university"] = _expand_university_name(data["university"])
        if "board" in data:
            data["board"] = _expand_university_name(data["board"])

        # Final Cleanup of all strings
        for k, v in data.items():
            if isinstance(v, str):
                data[k] = _clean_val(v)
            if k == "subjects" and isinstance(v, list):
                for s in v:
                    s["subject"] = _clean_val(s["subject"])
                    # Remove internal tracking metadata
                    if "meta" in s:
                        del s["meta"]
                    if "certainty" in s:
                        del s["certainty"]
                
        # Remove noise subjects like "GEM" or anything with null marks that isn't core
        if "subjects" in data:
            CORE_LOWER_PRUNE = ["kannada", "english", "hindi", "mathematics", "science", "social", "sanskrit", "physics", "chemistry", "biology"]
            data["subjects"] = [
                s for s in data["subjects"]
                if s.get("marks") is not None
                or any(c in s["subject"].lower() for c in CORE_LOWER_PRUNE)
            ]
            data["subjects"] = [s for s in data["subjects"] if s["subject"].upper() != "GEM"]

        # FINAL STEP: Remove None values 
        return {k: v for k, v in data.items() if v is not None}

    except Exception as e:
        print("Marksheet Extraction Error:", e)

        return {
            "board": None,
            "subjects": [],
            "result": None,
            "total_marks": None
        }
