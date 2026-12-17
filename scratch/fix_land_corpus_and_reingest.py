"""
NyayaSathi Land Corpus Fix & Reingestion Tool
1. Merges sub-clause bullet fragments (chunks under 100 chars like दफा ९. क), ख), ग), घ)...) into proper contextual chunks.
2. Removes redundant amendment history headers from land_chunks.json.
3. Incorporates Part 4 (Property, Land Encroachment, Possession, Registration - दफा २१५ to ३०६)
   from मुलुकी देवानी संहिता into the land collection, ensuring complete legal coverage for
   queries like 'मेरो जमिन मा अरुले कब्जा गरियो के गर्ने'.
4. Re-ingests nyayasathi_land into ChromaDB.
"""

import os
import sys
import json
import re

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from scratch.reingest_collection import reingest

def clean_and_augment_land_corpus():
    land_path = os.path.join("output", "land_chunks.json")
    family_path = os.path.join("output", "family_chunks.json")

    with open(land_path, "r", encoding="utf-8") as f:
        land_chunks = json.load(f)

    with open(family_path, "r", encoding="utf-8") as f:
        family_chunks = json.load(f)

    print(f"Original land chunks: {len(land_chunks)}")

    # 1. Filter out amendment date headers (e.g., 'भूमि सम्बन्धी (प्रथम संशोधन) ऐन, २०२२')
    filtered_land = []
    for c in land_chunks:
        t = c["text"].strip()
        # Skip pure amendment listing lines
        if "संशोधन) ऐन" in t and len(t) < 100:
            continue
        filtered_land.append(c)

    print(f"After removing amendment header chunks: {len(filtered_land)}")

    # 2. Merge consecutive sub-clause bullet fragments (e.g. दफा ९. क), ख), ग), घ)...)
    merged_land = []
    i = 0
    while i < len(filtered_land):
        curr = filtered_land[i]
        curr_text = curr["text"].strip()
        
        # Check if this is a tiny clause bullet item (less than 120 chars with bullet marker)
        is_bullet = bool(re.search(r'^[दफा\s\d\.]*[क-ह]\)', curr_text)) and len(curr_text) < 120
        
        if is_bullet and len(merged_land) > 0:
            # Merge with the previous chunk instead of standing alone
            prev = merged_land[-1]
            prev["text"] = prev["text"].rstrip() + "\n" + curr_text
        else:
            merged_land.append(curr)
        i += 1

    print(f"After merging bullet clause fragments: {len(merged_land)}")

    # 3. Add Property, Possession, Boundary & Encroachment chunks from Civil Code (मुलुकी देवानी संहिता)
    # Sections 215 to 306 deal specifically with:
    # - सम्पत्ति अनतिक्रम्य हुने (Section 277)
    # - अर्काको जग्गा भोगचलन गर्न नहुने (Section 287)
    # - जग्गाको सिमाना, साँध, मिचाहा, कुलो (Sections 288-305)
    # - सरकारी, सार्वजनिक तथा सामुदायिक जग्गा कब्जा गर्न नहुने (Section 306)
    property_sections = []
    for c in family_chunks:
        if c.get("metadata", {}).get("act_name") == "मुलुकी देवानी संहिता ऐन, २०७४":
            text = c["text"]
            sec = c.get("metadata", {}).get("section_number") or ""
            # Match property, possession, encroachment, boundary sections
            if any(term in text for term in ["भोगचलन", "अतिक्रमण", "च्यापी, मिची", "खिचोला", "सम्पत्ति अनतिक्रम्य", "जग्गा आवाद", "कब्जा गर्न नहुने", "सिमाना", "साँध"]):
                # Tag as land domain for the land collection
                new_chunk = {
                    "text": text,
                    "metadata": {
                        "domain": "land",
                        "act_name": c["metadata"].get("act_name"),
                        "chapter": c["metadata"].get("chapter", "सम्पत्ति सम्बन्धी व्यवस्था"),
                        "section_number": sec,
                        "language": c["metadata"].get("language", "ne")
                    }
                }
                property_sections.append(new_chunk)

    print(f"Extracted {len(property_sections)} relevant Property & Encroachment chunks from Civil Code.")

    # Combine and save
    final_land = merged_land + property_sections
    print(f"Final augmented and cleaned land corpus: {len(final_land)} chunks.")

    # Backup original and write new
    backup_path = os.path.join("output", "land_chunks.json.bak2")
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(land_chunks, f, ensure_ascii=False, indent=2)

    with open(land_path, "w", encoding="utf-8") as f:
        json.dump(final_land, f, ensure_ascii=False, indent=2)

    print(f"Successfully saved updated corpus to {land_path}.")

    # 4. Re-ingest into ChromaDB
    print("\nRe-ingesting 'nyayasathi_land' into ChromaDB...")
    reingest("land", batch_size=32)

if __name__ == "__main__":
    clean_and_augment_land_corpus()
