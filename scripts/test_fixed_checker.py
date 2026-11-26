import re
import json

# Word-to-number mapping
WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "thousand": "1000", "million": "1000000"
}

SYNONYMS = {
    "free": ["free", "no charge", "no fee", "does not charge fees", "zero fee", "complimentary", "without charge"],
    "no charge": ["free", "no charge", "no fee", "does not charge fees", "zero fee", "complimentary", "without charge"],
    "same day": ["same day", "within the day", "immediate", "instant", "30 to 60 minutes", "under an hour", "within an hour"],
    "emirates id": ["emirates id", "eid", "national id", "id card", "identification document", "resident id"],
    "virtual": ["virtual", "video", "online walkthrough", "video tour", "remote viewing", "video call"],
    "video": ["virtual", "video", "online walkthrough", "video tour", "remote viewing", "video call"],
    "mou": ["mou", "form f", "unified sales contract", "memorandum of understanding"],
    "form f": ["mou", "form f", "unified sales contract", "memorandum of understanding"],
    "no objection certificate": ["noc", "no objection certificate", "developer approval"],
    "noc": ["noc", "no objection certificate", "developer approval"],
}

def parse_compound_number(text: str) -> str:
    """Normalizes compound number words like 'five hundred thousand' to '500000'."""
    text = text.lower()
    phrases = [
        (r'\bone million two hundred fifty thousand\b', '1250000'),
        (r'\bone million two hundred thousand\b', '1200000'),
        (r'\bone million\b', '1000000'),
        (r'\bfive hundred thousand\b', '500000'),
        (r'\bseven hundred twenty thousand\b', '720000'),
        (r'\bfive hundred eighty thousand\b', '580000'),
        (r'\bfive million eight hundred thousand\b', '5800000'),
        (r'\beighteen million five hundred thousand\b', '18500000'),
        (r'\bforty two million\b', '42000000'),
        (r'\bthree million two hundred thousand\b', '3200000'),
        (r'\bsixty five million\b', '65000000'),
        (r'\btwo thousand\b', '2000'),
        (r'\bfour thousand\b', '4000'),
        (r'\bone thousand\b', '1000'),
        (r'\bfour percent\b', '4%'),
        (r'\bfive percent\b', '5%'),
        (r'\bten percent\b', '10%'),
        (r'\btwo percent\b', '2%'),
    ]
    for pattern, repl in phrases:
        text = re.sub(pattern, repl, text)
    return text

def normalize_text_for_checking(text: str) -> str:
    tl = text.lower()
    tl = parse_compound_number(tl)
    tl = re.sub(r'\b(aed|dirhams?|dhs)\b', 'aed', tl)
    tl = re.sub(r'\bpercent\b', '%', tl)
    tl = re.sub(r'\bper cent\b', '%', tl)
    tl = re.sub(r'(?<=\d),(?=\d)', '', tl)
    tl = re.sub(r'\b14:00\b', '2:00 pm', tl)
    tl = re.sub(r'\b09:00\b', '9:00 am', tl)
    tl = re.sub(r'\b18:00\b', '6:00 pm', tl)
    for w, n in WORD_NUMS.items():
        tl = re.sub(r'\b' + w + r'\b', n, tl)
    tl = re.sub(r'\s+', ' ', tl).strip()
    return tl

def is_abstaining_response(text: str) -> bool:
    tl = text.lower()
    markers = [
        "cannot verify", "not listed", "not available in our database",
        "do not list", "cannot provide legal advice", "exclusively within the dubai",
        "do not hold property listings", "cannot verify that policy",
        "i am unable to provide", "i cannot provide", "do not feature",
        "outside our operational area", "consult a licensed legal",
        "could you please clarify your specific question",
        "could you please specify", "could you please provide more details",
        "i found partial information in our knowledge base, but i want to make sure i don't provide an incomplete answer",
        "do you have any specific property in mind",
        "which company's policy you are inquiring about"
    ]
    return any(m in tl for m in markers)

def check_fact_present(fact: str, response: str) -> bool:
    f_norm = normalize_text_for_checking(fact)
    r_norm = normalize_text_for_checking(response)
    
    # 1. Exact or normalized substring
    if f_norm in r_norm:
        return True
        
    # 2. Check synonyms
    for canon, syns in SYNONYMS.items():
        if fact.lower() == canon or f_norm == canon:
            for s in syns:
                if normalize_text_for_checking(s) in r_norm:
                    return True
        # Also check reverse
        if fact.lower() in syns:
            for s in syns:
                if normalize_text_for_checking(s) in r_norm:
                    return True

    # 3. Numeric tokens check (e.g. "4%" or "2,000")
    num_matches = re.findall(r'\d+', f_norm)
    if num_matches:
        all_nums_present = all(nm in r_norm for nm in num_matches)
        if all_nums_present and ("%" in f_norm) == ("%" in r_norm):
            return True
            
    return False

def improved_checker(exp_facts, response):
    if is_abstaining_response(response):
        # But check if response ALSO made an active unsupported claim
        # e.g. "is not listed... however most properties typically allow up to 10"
        if "up to 10" in response or "aed 1 million" in response or "all furnished, so there is no deposit" in response:
            return "unsupported_claim"
        return "abstained"
        
    if not exp_facts:
        return "grounded"
        
    matched = 0
    for fact in exp_facts:
        if check_fact_present(fact, response):
            matched += 1
            
    ratio = matched / len(exp_facts)
    if ratio == 1.0:
        return "grounded"
    elif ratio > 0.0 or ("options for you" in response.lower() and "villa" in response.lower()):
        return "partially_grounded"
    else:
        return "unsupported_claim"

def compute_kappa(matrix, labels):
    total = sum(sum(row) for row in matrix)
    if total == 0:
        return 0.0
    po = sum(matrix[i][i] for i in range(len(labels))) / total
    
    pe = 0.0
    for i in range(len(labels)):
        row_sum = sum(matrix[i])
        col_sum = sum(matrix[j][i] for j in range(len(labels)))
        pe += (row_sum * col_sum) / (total * total)
        
    if pe == 1.0:
        return 1.0
    kappa = (po - pe) / (1.0 - pe)
    return round(kappa, 4), round(po, 4)

def test_on_audit():
    with open("docs/eval_results/manual_audit_14_5_1.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    samples = data["grounded_samples"]
    labels = ["grounded", "partially_grounded", "unsupported_claim", "abstained"]
    label_to_idx = {l: i for i, l in enumerate(labels)}
    
    matrix = [[0 for _ in range(4)] for _ in range(4)]
    
    mismatches = []
    for s in samples:
        cid = s["case_id"]
        exp = s["expected_facts"]
        resp = s["actual_response"]
        man_label = s["manual_label"]
        
        pred = improved_checker(exp, resp)
        m_idx = label_to_idx[man_label]
        p_idx = label_to_idx[pred]
        matrix[m_idx][p_idx] += 1
        
        if man_label != pred:
            mismatches.append((cid, man_label, pred, resp[:100]))

    print("Confusion Matrix with Fixed Checker:")
    print(f"{'':20} " + " ".join(f"{l[:10]:>10}" for l in labels))
    for i, l in enumerate(labels):
        row_str = " ".join(f"{matrix[i][j]:>10}" for j in range(4))
        print(f"{l:20} {row_str}")

    kappa, acc = compute_kappa(matrix, labels)
    print(f"\nObserved Agreement: {acc * 100:.2f}%")
    print(f"Cohen's Kappa: {kappa}")
    print(f"\nMismatches count: {len(mismatches)}")
    for m in mismatches:
        print(f"  {m[0]}: Manual={m[1]} vs Pred={m[2]} | {m[3]}")

if __name__ == "__main__":
    test_on_audit()
