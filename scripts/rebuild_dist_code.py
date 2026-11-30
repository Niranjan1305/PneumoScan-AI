import os
import zipfile


def build_code_zip():
  os.makedirs("dist", exist_ok=True)
  zip_path = "dist/code.zip"

  exclude_dirs = {
      ".venv",
      ".git",
      "models",
      "results",
      "dist",
      "__pycache__",
      ".pytest_cache",
  }

  included_count = 0
  with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk("."):
      # Skip excluded directories
      dirs[:] = [
          d
          for d in dirs
          if d not in exclude_dirs
          and not d.startswith(".")
          and not (
              os.path.normpath(os.path.join(root, d))
              == os.path.normpath("data/chest_xray")
          )
      ]

      norm_root = os.path.normpath(root)
      if norm_root == "data\\chest_xray" or norm_root == "data/chest_xray":
        continue
      if any(part in exclude_dirs for part in norm_root.split(os.sep)):
        continue

      for f in files:
        if (
            f.endswith(".pth")
            or f.endswith(".pyc")
            or f == ".DS_Store"
            or f.endswith(".zip")
        ):
          continue
        # Also exclude chest_xray files
        file_path = os.path.join(root, f)
        rel_path = os.path.normpath(file_path).replace("\\", "/")
        if rel_path.startswith("data/chest_xray/"):
          continue

        zf.write(file_path, rel_path)
        included_count += 1

  # Verification
  with zipfile.ZipFile(zip_path, "r") as zf:
    names = set(zf.namelist())

  must_have = [
      "data/patient_aware_splits.csv",
      "configs/densenet121.yaml",
      "scripts/train.py",
      "scripts/tune_thresholds.py",
      "scripts/evaluate.py",
      "scripts/plot_shortcut_audit.py",
      "notebooks/shortcut_audit_colab.ipynb",
      "notebooks/run_on_colab.ipynb",
      "app/app.py",
      "app/engine.py",
  ]
  for mh in must_have:
    assert mh in names, f"Required file {mh} missing from {zip_path}!"

  size_bytes = os.path.getsize(zip_path)
  size_mb = size_bytes / (1024 * 1024)
  print(f"[Success] Rebuilt {zip_path}")
  print(f"Total files packaged: {included_count}")
  print(f"Archive size: {size_bytes} bytes ({size_mb:.2f} MB)")
  print("\nVerified critical entries in code.zip:")
  for mh in must_have:
    print(f"  ✓ {mh}")


if __name__ == "__main__":
  build_code_zip()
