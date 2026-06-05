"""
AI Contract Intelligence System — Synthetic Dataset Generator
Generates realistic contract clauses for training and evaluation.
Based on ContractNLI structure (https://stanfordnlp.github.io/contract-nli/)
"""

import json
import random

random.seed(42)

CLAUSE_TEMPLATES = {
    "Termination": [
        "Either party may terminate this agreement upon {n} days written notice to the other party.",
        "This contract shall terminate automatically upon the occurrence of any of the following events.",
        "The company reserves the right to terminate this agreement immediately for cause.",
        "Termination of this agreement shall not relieve either party of obligations incurred prior to termination.",
        "Upon termination, all licenses granted hereunder shall immediately cease and terminate.",
        "Either party may terminate this agreement without cause by providing {n} days prior written notice.",
        "This agreement may be terminated by mutual written consent of both parties at any time.",
        "In the event of a material breach, the non-breaching party may terminate this contract with {n} days notice.",
        "The client may terminate services immediately if the service provider fails to meet performance benchmarks.",
        "Termination rights are non-transferable and may not be assigned to any third party.",
        "Upon early termination, the client shall pay all fees due through the termination date.",
        "The agreement shall terminate upon expiration of the initial term unless renewed by both parties.",
        "Either party may terminate this agreement if the other party becomes insolvent or bankrupt.",
        "Notice of termination must be delivered in writing via certified mail or electronic means.",
        "Post-termination obligations including confidentiality shall survive the expiration of this agreement.",
    ],
    "Payment": [
        "Payment shall be made within {n} days of receipt of invoice.",
        "The client agrees to pay a monthly retainer of the agreed amount on the first business day.",
        "All payments are due within {n} days net from the date of invoice.",
        "Late payments shall accrue interest at a rate of {r}% per month.",
        "The service fee shall be paid in full prior to commencement of any services.",
        "Invoices unpaid after {n} days shall be subject to a late fee of {r}% of the outstanding balance.",
        "Payment must be made by wire transfer, check, or approved electronic payment method.",
        "The contractor shall submit invoices on a monthly basis for services rendered.",
        "All fees are exclusive of applicable taxes which shall be the sole responsibility of the client.",
        "Disputed invoices must be raised within {n} days of receipt with written explanation.",
        "The client shall reimburse all pre-approved expenses within {n} days of submission.",
        "Payment obligations shall survive termination of this agreement for services already rendered.",
        "The pricing structure shall be reviewed annually and may be adjusted with {n} days advance notice.",
        "The company reserves the right to suspend services for accounts overdue by more than {n} days.",
        "All amounts payable hereunder are in US dollars unless otherwise agreed in writing.",
    ],
    "Confidentiality": [
        "Each party agrees to keep confidential all proprietary information disclosed by the other party.",
        "Confidential information shall not be disclosed to any third party without prior written consent.",
        "The receiving party shall protect confidential information with at least the same degree of care.",
        "This confidentiality obligation shall survive termination of the agreement for a period of {n} years.",
        "Confidential information does not include information that is publicly available through no fault of the receiving party.",
        "The employee agrees not to disclose trade secrets or proprietary information during or after employment.",
        "All data, documents, and materials shared under this agreement are deemed confidential by default.",
        "The receiving party may disclose confidential information only to employees who have a need to know.",
        "Upon termination, all confidential materials must be returned or destroyed with written confirmation.",
        "Breach of confidentiality obligations shall entitle the disclosing party to seek injunctive relief.",
        "The parties acknowledge that monetary damages may be insufficient remedy for breach of confidentiality.",
        "Confidential information may be disclosed to regulatory authorities as required by applicable law.",
        "This non-disclosure obligation applies to all employees, contractors, and agents of the receiving party.",
        "The parties shall maintain confidentiality of the terms and conditions of this agreement.",
        "Confidential information shared verbally shall be confirmed in writing within {n} days to be protected.",
    ],
    "Liability": [
        "Neither party shall be liable for indirect, incidental, or consequential damages arising from this agreement.",
        "The total liability of either party shall not exceed the total fees paid in the preceding {n} months.",
        "Each party shall indemnify and hold harmless the other party from claims arising from its own negligence.",
        "The company shall not be liable for any losses resulting from circumstances beyond its reasonable control.",
        "Liability for personal injury or property damage caused by negligence shall not be limited by this clause.",
        "The service provider's liability is limited to the direct damages caused by its own proven fault.",
        "Neither party waives any liability for fraud, willful misconduct, or gross negligence.",
        "The client assumes full responsibility for all outcomes arising from its use of the delivered services.",
        "Liability caps established in this agreement apply cumulatively across all claims in a given year.",
        "The parties agree that the liability limitations herein reflect a fair allocation of risk.",
        "In no event shall either party be liable for loss of data or business interruption.",
        "The aggregate liability under this agreement shall not exceed the contract value for the current term.",
        "Liability for third-party claims shall be limited to the extent caused by the breaching party.",
        "The company shall not be held liable for service unavailability due to scheduled maintenance windows.",
        "Both parties acknowledge the limitations of liability are an essential element of the basis of the bargain.",
    ],
    "Non-Compete": [
        "The employee agrees not to engage in any competing business for a period of {n} years after termination.",
        "During the term and for {n} months thereafter, the contractor shall not solicit clients of the company.",
        "The non-compete restriction applies within a {n} mile radius of the company's primary place of business.",
        "The employee shall not directly or indirectly work for a competitor for {n} years post-employment.",
        "Non-solicitation obligations prevent the hiring of any company employees for a period of {n} years.",
        "The parties agree that the non-compete clause is reasonable in scope, duration, and geographic area.",
        "Violation of non-compete obligations shall entitle the company to seek injunctive relief immediately.",
        "The non-compete applies to all products and services substantially similar to those offered by the company.",
        "In exchange for signing the non-compete, the employee receives additional compensation as consideration.",
        "The non-compete shall not prevent the employee from working in an unrelated field or industry.",
        "The company may waive non-compete obligations in writing at its sole discretion.",
        "Non-compete covenants shall be enforceable to the maximum extent permitted by applicable law.",
        "If any part of the non-compete is unenforceable, it shall be modified to the minimum extent necessary.",
        "The contractor agrees not to develop competing software products during the term of this agreement.",
        "Non-compete obligations are binding on the employee's successors and permitted assigns.",
    ],
}

CLAUSE_LABELS = list(CLAUSE_TEMPLATES.keys())

def generate_dataset(n_samples=1500):
    data = []
    for i in range(n_samples):
        label = random.choice(CLAUSE_LABELS)
        template = random.choice(CLAUSE_TEMPLATES[label])
        text = template.format(
            n=random.choice([7, 14, 30, 60, 90, 2, 3, 5]),
            r=random.choice([1.5, 2.0, 1.0, 2.5])
        )
        # Add some natural variation
        prefixes = [
            "", "", "",  # no prefix (most common)
            "WHEREAS, ",
            "The parties agree that ",
            "It is understood that ",
            "Notwithstanding anything to the contrary, ",
        ]
        suffix_options = [
            "", "", "",
            " This provision shall be strictly enforced.",
            " Both parties acknowledge this obligation.",
            " Written confirmation is required.",
        ]
        text = random.choice(prefixes) + text + random.choice(suffix_options)
        data.append({
            "id": f"contract_{i+1:04d}",
            "text": text.strip(),
            "label": label,
            "label_id": CLAUSE_LABELS.index(label)
        })
    return data

if __name__ == "__main__":
    dataset = generate_dataset(1500)
    with open("data/contracts.json", "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"Generated {len(dataset)} contract clauses")
    print("Label distribution:")
    from collections import Counter
    counts = Counter(d["label"] for d in dataset)
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
