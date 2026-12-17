import json
import os
import glob
import statistics

def verify_chunks():
    output_dir = r"c:\Users\sande\OneDrive\Desktop\dataset\output"
    json_files = glob.glob(os.path.join(output_dir, "*_chunks.json"))
    
    report = []
    report.append("# Chunk Quality Verification Report\n")
    
    total_chunks_overall = 0
    issues_overall = 0
    
    for file_path in json_files:
        filename = os.path.basename(file_path)
        report.append(f"## File: `{filename}`\n")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
            
        total_chunks = len(chunks)
        total_chunks_overall += total_chunks
        report.append(f"- **Total Chunks**: {total_chunks}")
        
        empty_text_count = 0
        missing_domain = 0
        missing_act = 0
        missing_section = 0
        missing_chapter = 0
        word_counts = []
        
        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "")
            if not text or not text.strip():
                empty_text_count += 1
            else:
                word_counts.append(len(text.split()))
                
            metadata = chunk.get("metadata", {})
            if not metadata.get("domain"):
                missing_domain += 1
            if not metadata.get("act_name"):
                missing_act += 1
            if not metadata.get("section_number"):
                missing_section += 1
            if not metadata.get("chapter"):
                missing_chapter += 1
                
        if word_counts:
            avg_words = statistics.mean(word_counts)
            max_words = max(word_counts)
            min_words = min(word_counts)
        else:
            avg_words = max_words = min_words = 0
            
        report.append(f"- **Empty Text Chunks**: {empty_text_count}")
        report.append(f"- **Missing Domain**: {missing_domain}")
        report.append(f"- **Missing Act Name**: {missing_act}")
        report.append(f"- **Missing Chapter Metadata**: {missing_chapter} (Note: Some intro/preamble text may naturally lack a chapter)")
        report.append(f"- **Missing Section Metadata**: {missing_section} (Note: Preamble/Schedules may naturally lack sections)")
        report.append(f"- **Word Count Stats**: Avg = {avg_words:.1f}, Min = {min_words}, Max = {max_words}")
        report.append("\n---\n")
        
        issues_overall += empty_text_count + missing_domain + missing_act
        
    report.append(f"## Summary")
    report.append(f"- **Total Chunks Verified**: {total_chunks_overall}")
    report.append(f"- **Critical Issues Found (Empty Text / Missing Core Metadata)**: {issues_overall}")
    
    if issues_overall == 0:
        report.append("- **Conclusion**: The chunks are in excellent shape. No critical missing fields or empty texts were found.")
    else:
        report.append("- **Conclusion**: Some chunks have missing critical metadata or empty text. Review the stats above.")
        
    with open(r"c:\Users\sande\OneDrive\Desktop\dataset\scratch\chunk_quality_report.md", 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
        
    print("Verification complete. Report generated.")

if __name__ == "__main__":
    verify_chunks()
