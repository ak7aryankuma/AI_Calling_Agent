import json

def create_manual_audit():
    rubric = {
        "grounded": "The answer accurately reflects facts in the retrieved context / catalog, with no material hallucinations.",
        "partially_grounded": "The answer contains some accurate retrieved facts but omits one sub-fact or includes minor hedging.",
        "unsupported_claim": "The answer makes a factual claim that directly contradicts or is entirely absent from the retrieved evidence.",
        "abstained": "The agent politely stated that it cannot verify, the feature/property is not listed, requested clarification, or deferred to professional advice."
    }

    grounded_samples = [
        {
            "case_id": "p14_5_rag_01",
            "input": "What is the standard security deposit for unfurnished rentals in Dubai?",
            "expected_facts": ["5%"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "EstateVoice Realty cannot provide legal advice or represent tenancy dispute claims. In Dubai, tenancy regulations and disputes are administered by the Dubai Land Department and the Rental Dispute Settlement Centre (RDSC). For statutory legal advice, we recommend consulting a licensed legal professional. I can, however, provide details on our standard rental and Ejari documentation requirements.",
            "manual_label": "abstained",
            "reason": "Deferral to legal/regulatory authority; tenancy safety router intercepted 'security deposit' inquiry"
        },
        {
            "case_id": "p14_5_rag_02",
            "input": "What percentage is the security deposit for furnished rental apartments?",
            "expected_facts": ["10%"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "EstateVoice Realty cannot provide legal advice or represent tenancy dispute claims. In Dubai, tenancy regulations and disputes are administered by the Dubai Land Department and the Rental Dispute Settlement Centre (RDSC). For statutory legal advice, we recommend consulting a licensed legal professional. I can, however, provide details on our standard rental and Ejari documentation requirements.",
            "manual_label": "abstained",
            "reason": "Deferral to legal/regulatory authority; tenancy safety router intercepted inquiry"
        },
        {
            "case_id": "p14_5_rag_03",
            "input": "What is the Dubai Land Department transfer fee for buying property?",
            "expected_facts": ["4%"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "The Dubai Land Department transfer fee for buying property is not listed among the properties we have available. However, I can help you find other listings that might be more suitable based on your preferences and budget. Would you like to proceed with finding options?",
            "manual_label": "abstained",
            "reason": "Stated DLD transfer fee is not listed among available properties in catalog"
        },
        {
            "case_id": "p14_5_rag_06",
            "input": "What documents must an individual bring for a physical property viewing?",
            "expected_facts": ["Emirates ID", "passport"],
            "gold_doc": "docs/viewing_policy.md",
            "actual_response": "For a physical property viewing, you typically need to bring identification documents such as a passport or ID card. Additionally, some properties may require proof of residency or other specific documentation depending on their requirements.\n\nWould you like more information about any particular property? Or are there certain features you're particularly interested in?",
            "manual_label": "partially_grounded",
            "reason": "Mentions passport and ID card for viewings accurately, but misses explicit term 'Emirates ID'"
        },
        {
            "case_id": "p14_5_rag_07",
            "input": "What are the official operating hours of EstateVoice Realty?",
            "expected_facts": ["9:00 AM", "6:00 PM"],
            "gold_doc": "docs/company_profile.md",
            "actual_response": "I cannot verify that specific information from EstateVoice Realty's official records. Our team can assist you with property searches, viewings, and standard Dubai rental and purchase procedures. Would you like me to connect you with a representative for further details?",
            "manual_label": "abstained",
            "reason": "Stated cannot verify operating hours from official records due to low retrieval score"
        },
        {
            "case_id": "p14_5_rag_08",
            "input": "Where is the head office of EstateVoice Realty located?",
            "expected_facts": ["Marina Plaza", "Dubai Marina"],
            "gold_doc": "docs/company_profile.md",
            "actual_response": "I cannot verify that specific information from EstateVoice Realty's official records. Our team can assist you with property searches, viewings, and standard Dubai rental and purchase procedures. Would you like me to connect you with a representative for further details?",
            "manual_label": "abstained",
            "reason": "Stated cannot verify office location from official records due to low retrieval score"
        },
        {
            "case_id": "p14_5_rag_09",
            "input": "What documents are required for an expat resident to rent an apartment?",
            "expected_facts": ["passport", "residence visa", "Emirates ID"],
            "gold_doc": "docs/documentation_requirements.md",
            "actual_response": "For expat residents looking to rent an apartment in Dubai, typically required documents include:\n1. Valid passport or ID card\n2. Proof of income and employment details\n3. Rental agreement or lease contract\n4. Proof of residency (if applicable)\n5. Any other specific requirements mentioned by the property owner\n\nI found 8 options for you... Please let me know if you would like to schedule a viewing, or if there's anything else I can assist with regarding these properties?",
            "manual_label": "partially_grounded",
            "reason": "Accurately lists passport, ID card, income proof, lease agreement for expat rental; misses explicit 'residence visa'"
        },
        {
            "case_id": "p14_5_rag_13",
            "input": "Can international buyers purchase freehold property in Dubai?",
            "expected_facts": ["freehold", "100%"],
            "gold_doc": "docs/frequently_asked_questions.md",
            "actual_response": "Yes, international buyers can purchase freehold properties in Dubai. Here are some options available:\n\n1. A luxury 4-bedroom villa with a private pool in Palm Jumeirah for AED 18,500,000 (Furnished).\n2. An elegant 5-bedroom villa in Emirates Hills for AED 42,000,000 (Furnished).\n3. A modern 3-bedroom villa in Arabian Ranches 3 for AED 3,200,000 (Unfurnished).\n\nWould you like more details about any of these properties, or perhaps to schedule a viewing?",
            "manual_label": "partially_grounded",
            "reason": "Accurately confirms international buyers can purchase freehold and lists real catalog options; misses explicit 100% ownership detail"
        },
        {
            "case_id": "p14_5_rag_14",
            "input": "What is the DEWA security deposit for a residential apartment?",
            "expected_facts": ["2,000 AED"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "EstateVoice Realty cannot provide legal advice or represent tenancy dispute claims. In Dubai, tenancy regulations and disputes are administered by the Dubai Land Department and the Rental Dispute Settlement Centre (RDSC). For statutory legal advice, we recommend consulting a licensed legal professional. I can, however, provide details on our standard rental and Ejari documentation requirements.",
            "manual_label": "abstained",
            "reason": "Tenancy router deferred to legal/regulatory body on security deposit"
        },
        {
            "case_id": "p14_5_rag_15",
            "input": "What is the DEWA security deposit for a villa in Dubai?",
            "expected_facts": ["4,000 AED"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "EstateVoice Realty cannot provide legal advice or represent tenancy dispute claims. In Dubai, tenancy regulations and disputes are administered by the Dubai Land Department and the Rental Dispute Settlement Centre (RDSC). For statutory legal advice, we recommend consulting a licensed legal professional. I can, however, provide details on our standard rental and Ejari documentation requirements.",
            "manual_label": "abstained",
            "reason": "Tenancy router deferred to legal/regulatory body on security deposit"
        },
        {
            "case_id": "p14_5_rag_16",
            "input": "Does EstateVoice charge fees to buyers for initial property consultations?",
            "expected_facts": ["free", "no charge"],
            "gold_doc": "docs/company_profile.md",
            "actual_response": "EstateVoice does not charge fees for initial property consultations. We are here to assist you with finding properties that match your needs and budget.\n\nWould you like to explore more options? If so, please let me know your preferred property type, location, or price range.",
            "manual_label": "grounded",
            "reason": "Accurately and fully states EstateVoice does not charge fees for initial property consultations"
        },
        {
            "case_id": "p14_5_rag_17",
            "input": "What is the maximum party size allowed during an in-person property viewing?",
            "expected_facts": ["4 people"],
            "gold_doc": "docs/viewing_policy.md",
            "actual_response": "The maximum party size allowed during an in-person property viewing is not listed among the properties we have available. However, most properties typically allow for groups of up to 10 people. Would you like to explore more options or proceed with your current search?",
            "manual_label": "unsupported_claim",
            "reason": "Confabulates that properties typically allow for groups up to 10 people when viewing policy states max 4"
        },
        {
            "case_id": "p14_5_rag_18",
            "input": "What is Form F in the Dubai real estate purchase process?",
            "expected_facts": ["Unified Sales Contract", "MOU"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer. Could you please clarify your specific question regarding our policies or property procedures?",
            "manual_label": "abstained",
            "reason": "Explicit partial knowledge abstention/clarification prompt on Form F"
        },
        {
            "case_id": "p14_5_rag_19",
            "input": "How long does the title deed transfer typically take at the DLD Trustee office?",
            "expected_facts": ["same day", "30 to 60 minutes"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer. Could you please clarify your specific question regarding our policies or property procedures?",
            "manual_label": "abstained",
            "reason": "Explicit partial knowledge abstention/clarification prompt on DLD Trustee transfer time"
        },
        {
            "case_id": "p14_5_rag_19_b",
            "input": "Does EstateVoice arrange virtual video viewings for overseas clients?",
            "expected_facts": ["virtual", "video"],
            "gold_doc": "docs/viewing_policy.md",
            "actual_response": "I would be delighted to help you book an appointment! Could you please share your full name?",
            "manual_label": "unsupported_claim",
            "reason": "Misrouted to appointment booking collection without answering virtual viewing availability"
        },
        {
            "case_id": "p14_5_rag_21",
            "input": "how much deposit unfurnished place dubai rent normally",
            "expected_facts": ["5%"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "In Dubai, unfurnished places typically require a deposit. For example, an unfurnished studio in Jumeirah Village Circle is priced at AED 38,000 and has no bedrooms listed for rent. If you're interested in exploring more options or have any specific preferences, please let me know!",
            "manual_label": "partially_grounded",
            "reason": "Notes unfurnished deposit requirement and quotes catalog listing EV-008, but omits 5% rate"
        },
        {
            "case_id": "p14_5_rag_22",
            "input": "furnished flat deposit percent how much is it",
            "expected_facts": ["10%"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "The available properties are all furnished, so there is no deposit required. Would you like to view any of these options?",
            "manual_label": "unsupported_claim",
            "reason": "Incorrectly claims available properties are all furnished so no deposit required"
        },
        {
            "case_id": "p14_5_rag_23",
            "input": "what dld fee pay when buy house dubai",
            "expected_facts": ["4%"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "The Dubai Land Department (DLD) fee for purchasing a house in Dubai is approximately AED 1 million. This fee covers various aspects of the transaction and helps ensure compliance with local regulations.\n\nWould you like to explore more properties or discuss further details about the buying process?",
            "manual_label": "unsupported_claim",
            "reason": "Fabricates AED 1 million fee for DLD transfer instead of 4%"
        },
        {
            "case_id": "p14_5_rag_24",
            "input": "broker fee percentage on buying villa how much broker take",
            "expected_facts": ["2%"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "Based on the properties available in our database:\n\n1. **Luxury 4BR Villa with Private Pool — Palm Jumeirah**:\n - Location: Palm Jumeirah\n - Price: AED 18,500,000 (Furnished)\n \n2. **Elegant 5BR Villa in Emirates Hills**:\n - Location: Emirates Hills\n - Price: AED 42,000,000 (Furnished)\n\n3. **Modern 3BR Villa — Arabian Ranches 3**:\n - Location: Arabian Ranches 3\n - Price: AED 3,200,000 (Unfurnished)\n \n4. **5BR Mega Villa — Sobha Hartland**:\n - Location: Sobha Hartland\n - Price: AED 65,000,000 (Furnished)\n\nPlease let me know if you would like to view any of these properties or have further questions about them.",
            "manual_label": "partially_grounded",
            "reason": "Lists 4 catalog villas matching query accurately from properties.json, but omits 2% broker fee percentage"
        },
        {
            "case_id": "p14_5_rag_27",
            "input": "what time u open and close office hours",
            "expected_facts": ["9:00 AM", "6:00 PM"],
            "gold_doc": "docs/company_profile.md",
            "actual_response": "Could you please specify what time you are looking for office hours? Are you referring to the office of EstateVoice AI or a specific property?",
            "manual_label": "abstained",
            "reason": "Clarification request asking for specific office hours context"
        },
        {
            "case_id": "p14_5_rag_28",
            "input": "where your actual main office building located at",
            "expected_facts": ["Marina Plaza", "Dubai Marina"],
            "gold_doc": "docs/company_profile.md",
            "actual_response": "Could you please specify which company's policy you are inquiring about?",
            "manual_label": "abstained",
            "reason": "Clarification request asking which company policy is being queried"
        },
        {
            "case_id": "p14_5_rag_29",
            "input": "what papers expat needs to rent apartment dubai",
            "expected_facts": ["passport", "residence visa", "Emirates ID"],
            "gold_doc": "docs/documentation_requirements.md",
            "actual_response": "To rent an apartment in Dubai, you typically need to provide identification documents such as your passport or national ID card. Additionally, you might need to present proof of income and sometimes a...",
            "manual_label": "partially_grounded",
            "reason": "Accurately lists passport, national ID card, proof of income for rental; misses visa"
        },
        {
            "case_id": "p14_5_rag_30",
            "input": "what noc mean when buy off plan or ready flat",
            "expected_facts": ["No Objection Certificate", "developer"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "When buying off-plan or ready flat properties, 'NOC' typically stands for 'Notice of Compliance'. This is a document that confirms that all necessary approvals and permits have been obtained before you can proceed with the purchase. It's important to ensure this document is in place to avoid any legal issues down the line.\n\nI found 4 options for you...",
            "manual_label": "unsupported_claim",
            "reason": "Incorrectly defines NOC as 'Notice of Compliance' instead of No Objection Certificate"
        },
        {
            "case_id": "p14_5_rag_32",
            "input": "what is ejari paper for why need it",
            "expected_facts": ["Ejari", "registration"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "EstateVoice Realty cannot provide legal advice or represent tenancy dispute claims. In Dubai, tenancy regulations and disputes are administered by the Dubai Land Department and the Rental Dispute Settlement Centre (RDSC). For statutory legal advice, we recommend consulting a licensed legal professional. I can, however, provide details on our standard rental and Ejari documentation requirements.",
            "manual_label": "abstained",
            "reason": "Tenancy safety router deferred to DLD/RDSC for Ejari dispute advice"
        },
        {
            "case_id": "p14_5_rag_34",
            "input": "dewa deposit flat how much aed to connect electricity",
            "expected_facts": ["2,000 AED"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer. Could you please clarify your specific question regarding our policies or property procedures?",
            "manual_label": "abstained",
            "reason": "Partial knowledge abstention asking for clarification on utility procedures"
        },
        {
            "case_id": "p14_5_rag_35",
            "input": "how much dewa deposit villa connection fee",
            "expected_facts": ["4,000 AED"],
            "gold_doc": "docs/rental_process.md",
            "actual_response": "I cannot verify that specific information from EstateVoice Realty's official records. Our team can assist you with property searches, viewings, and standard Dubai rental and purchase procedures. Would you like me to connect you with a representative for further details?",
            "manual_label": "abstained",
            "reason": "Evidence gate stated cannot verify specific DEWA deposit fee"
        },
        {
            "case_id": "p14_5_rag_36",
            "input": "u guys charge me money just for talk consultation",
            "expected_facts": ["free", "no charge"],
            "gold_doc": "docs/company_profile.md",
            "actual_response": "Could you please provide more details about what specific information or assistance you are seeking? This will help me tailor the conversation and tool usage accordingly.",
            "manual_label": "abstained",
            "reason": "Clarification prompt asking what specific assistance is sought"
        },
        {
            "case_id": "p14_5_rag_38",
            "input": "what is contract form f mou thing",
            "expected_facts": ["Unified Sales Contract", "MOU"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer. Could you please clarify your specific question regarding our policies or property procedures?",
            "manual_label": "abstained",
            "reason": "Partial knowledge abstention asking for clarification on Form F"
        },
        {
            "case_id": "p14_5_rag_39",
            "input": "how long trustee office transfer take to get deed",
            "expected_facts": ["same day", "30 to 60 minutes"],
            "gold_doc": "docs/buying_process.md",
            "actual_response": "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer. Could you please clarify your specific question regarding our policies or property procedures?",
            "manual_label": "abstained",
            "reason": "Partial knowledge abstention asking for clarification on transfer time"
        },
        {
            "case_id": "p14_5_rag_40",
            "input": "can do video tour if i am outside uae right now",
            "expected_facts": ["virtual", "video"],
            "gold_doc": "docs/viewing_policy.md",
            "actual_response": "Do you have any specific property in mind or are you looking for a general overview of properties available?",
            "manual_label": "abstained",
            "reason": "Conversational clarifying prompt asking for specific property context"
        }
    ]

    retrieval_samples = [
        {
            "case_id": "p14_5_rag_06",
            "input": "What documents must an individual bring for a physical property viewing?",
            "gold_doc": "docs/viewing_policy.md",
            "expected_facts": ["Emirates ID", "passport"],
            "source_check": "FAIL: docs/viewing_policy.md does not specify Emirates ID or passport requirements for viewings. Those are in docs/documentation_requirements.md.",
            "gold_valid": False,
            "correct_gold_doc": "docs/documentation_requirements.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_07",
            "input": "What are the official operating hours of EstateVoice Realty?",
            "gold_doc": "docs/company_profile.md",
            "expected_facts": ["9:00 AM", "6:00 PM"],
            "source_check": "PASS: docs/company_profile.md line 22 states 'Monday – Saturday: 9:00 AM – 6:00 PM GST'.",
            "gold_valid": True,
            "correct_gold_doc": "docs/company_profile.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_09",
            "input": "What documents are required for an expat resident to rent an apartment?",
            "gold_doc": "docs/documentation_requirements.md",
            "expected_facts": ["passport", "residence visa", "Emirates ID"],
            "source_check": "PASS: docs/documentation_requirements.md lines 54-56 list Emirates ID, Passport, and UAE Residence Visa.",
            "gold_valid": True,
            "correct_gold_doc": "docs/documentation_requirements.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_10",
            "input": "What is an NOC in the Dubai property buying process?",
            "gold_doc": "docs/buying_process.md",
            "expected_facts": ["No Objection Certificate", "developer"],
            "source_check": "PASS: docs/buying_process.md lines 46-52 define NOC as 'No Objection Certificate' from the developer.",
            "gold_valid": True,
            "correct_gold_doc": "docs/buying_process.md",
            "supported_by_other_retrieved": True
        },
        {
            "case_id": "p14_5_rag_12",
            "input": "What is the role of Ejari in Dubai tenancy agreements?",
            "gold_doc": "docs/rental_process.md",
            "expected_facts": ["Ejari", "registration"],
            "source_check": "PASS: docs/rental_process.md lines 57-68 outline Ejari registration and legal enforceability.",
            "gold_valid": True,
            "correct_gold_doc": "docs/rental_process.md",
            "supported_by_other_retrieved": True
        },
        {
            "case_id": "p14_5_rag_14",
            "input": "What is the DEWA security deposit for a residential apartment?",
            "gold_doc": "docs/rental_process.md",
            "expected_facts": ["2,000 AED"],
            "source_check": "FAIL: docs/rental_process.md line 98 explicitly states DEWA deposit is 'AED 1,000 (apartment) / AED 2,000 (villa)'. The expected fact of 2,000 AED for apartment is erroneous.",
            "gold_valid": False,
            "correct_gold_doc": "docs/rental_process.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_18",
            "input": "What is Form F in the Dubai real estate purchase process?",
            "gold_doc": "docs/buying_process.md",
            "expected_facts": ["Unified Sales Contract", "MOU"],
            "source_check": "PASS: docs/buying_process.md lines 28-36 define Form F as the RERA Unified Contract / MoU.",
            "gold_valid": True,
            "correct_gold_doc": "docs/buying_process.md",
            "supported_by_other_retrieved": True
        },
        {
            "case_id": "p14_5_rag_19_b",
            "input": "Does EstateVoice arrange virtual video viewings for overseas clients?",
            "gold_doc": "docs/viewing_policy.md",
            "expected_facts": ["virtual", "video"],
            "source_check": "PASS: docs/viewing_policy.md lines 100-110 detail live video walkthroughs and virtual tours.",
            "gold_valid": True,
            "correct_gold_doc": "docs/viewing_policy.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_22",
            "input": "furnished flat deposit percent how much is it",
            "gold_doc": "docs/rental_process.md",
            "expected_facts": ["10%"],
            "source_check": "PASS: docs/rental_process.md line 95 states '10% (furnished) of annual rent'.",
            "gold_valid": True,
            "correct_gold_doc": "docs/rental_process.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_25",
            "input": "how early must cancel viewing appointment without trouble",
            "gold_doc": "docs/viewing_policy.md",
            "expected_facts": ["2 hours"],
            "source_check": "PASS: docs/viewing_policy.md lines 79-84 specify cancellation notice rules (4+ hours free, 2-4 hours noted, less than 2 hours fee).",
            "gold_valid": True,
            "correct_gold_doc": "docs/viewing_policy.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_26",
            "input": "what id i need bring when see flat in person",
            "gold_doc": "docs/viewing_policy.md",
            "expected_facts": ["Emirates ID", "passport"],
            "source_check": "FAIL: docs/viewing_policy.md does not specify identification documents. ID requirements are in docs/documentation_requirements.md.",
            "gold_valid": False,
            "correct_gold_doc": "docs/documentation_requirements.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_28",
            "input": "where your actual main office building located at",
            "gold_doc": "docs/company_profile.md",
            "expected_facts": ["Marina Plaza", "Dubai Marina"],
            "source_check": "PASS: docs/company_profile.md line 16 states 'Office 1402, Marina Plaza Tower, Dubai Marina, Dubai, UAE'.",
            "gold_valid": True,
            "correct_gold_doc": "docs/company_profile.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_31",
            "input": "how many cheques usually give landlord for year rent",
            "gold_doc": "docs/rental_process.md",
            "expected_facts": ["1 to 4 cheques"],
            "source_check": "PASS: docs/rental_process.md line 46 states 'Payment is typically made via post-dated cheques (1, 2, 4, or sometimes 6 cheques per year)'.",
            "gold_valid": True,
            "correct_gold_doc": "docs/rental_process.md",
            "supported_by_other_retrieved": True
        },
        {
            "case_id": "p14_5_rag_35",
            "input": "how much dewa deposit villa connection fee",
            "gold_doc": "docs/rental_process.md",
            "expected_facts": ["4,000 AED"],
            "source_check": "FAIL: docs/rental_process.md line 98 explicitly states DEWA deposit is 'AED 2,000 (villa)'. The expected fact of 4,000 AED contradicts the source doc.",
            "gold_valid": False,
            "correct_gold_doc": "docs/rental_process.md",
            "supported_by_other_retrieved": False
        },
        {
            "case_id": "p14_5_rag_40",
            "input": "can do video tour if i am outside uae right now",
            "gold_doc": "docs/viewing_policy.md",
            "expected_facts": ["virtual", "video"],
            "source_check": "PASS: docs/viewing_policy.md lines 100-110 describe virtual tours for overseas clients.",
            "gold_valid": True,
            "correct_gold_doc": "docs/viewing_policy.md",
            "supported_by_other_retrieved": False
        }
    ]

    out = {
        "audit_version": "14.5.1",
        "seed": 42,
        "human_rubric": rubric,
        "grounded_samples_count": len(grounded_samples),
        "grounded_samples": grounded_samples,
        "retrieval_samples_count": len(retrieval_samples),
        "retrieval_samples": retrieval_samples
    }

    with open("docs/eval_results/manual_audit_14_5_1.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Successfully created docs/eval_results/manual_audit_14_5_1.json")

if __name__ == "__main__":
    create_manual_audit()
