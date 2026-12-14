from huggingface_hub import snapshot_download

if __name__ == "__main__":
    snapshot_download(
        repo_id="XuanLanh24062809/Fine-Grained-Hallucination-Detection",
        local_dir="models",
    )
    print("Da tai xong toan bo model vao thu muc models/")
