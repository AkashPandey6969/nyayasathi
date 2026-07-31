import os
import shutil

base_dir = r"c:\Users\sande\OneDrive\Desktop\dataset"
data_dir = os.path.join(base_dir, "data")
output_dir = os.path.join(base_dir, "output")

domains = {
    "criminal": [
        "मुलुकी-अपराध-संहिता-ऐन-२०७४_cleaned.txt",
        "parmad_cleaned.txt"
    ],
    "family": [
        "मुलुकी_देवानी_(संहिता) ऐन,_२०७४_cleaned.txt",
        "children's act 075_cleaned.txt",
        "15.घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६_vq6r3kv_cleaned.txt"
    ],
    "land": [
        "6.भम_समबनध_ऐन_२०२१_cleaned.txt",
        "land revenue act 034_cleaned.txt",
        "land acqusition acr 034_cleaned.txt"
    ]
}

os.makedirs(output_dir, exist_ok=True)

for domain, files in domains.items():
    domain_dir = os.path.join(data_dir, domain)
    os.makedirs(domain_dir, exist_ok=True)
    
    for filename in files:
        src = os.path.join(base_dir, filename)
        dst = os.path.join(domain_dir, filename)
        if os.path.exists(src):
            if os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)
            print(f"Moved a file to {domain}/")
        else:
            print(f"Warning: A file not found in {base_dir}")
