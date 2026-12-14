from huggingface_hub import snapshot_download

if __name__ == "__main__":
    snapshot_download(
        repo_id="LanhVo24062809/context_hallucination_detection_models",
        local_dir="models",
    )
    print("Da tai xong toan bo model vao thu muc models/")
