"""
Generic Kaggle data downloader — fully interactive.

Just run:  python download_data.py
and follow the prompts.

Prerequisites:
    1. pip install kaggle
    2. Place your API token at ~/.kaggle/kaggle.json
       (Download from https://www.kaggle.com/settings -> "Create New Token")
    3. For competitions, accept the rules on the competition page first.
"""

import os
import subprocess
import sys
import zipfile


def ensure_kaggle_installed():
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("kaggle package not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])


def extract_zips(directory):
    for fname in os.listdir(directory):
        if fname.endswith(".zip"):
            zip_path = os.path.join(directory, fname)
            print(f"  Extracting {fname}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(directory)
            os.remove(zip_path)
            print(f"  Extracted and removed {fname}.")


def parse_kaggle_url(url):
    """Parse a Kaggle URL into (source_type, identifier)."""
    from urllib.parse import urlparse

    path = urlparse(url).path.strip("/").split("/")

    if len(path) >= 2 and path[0] == "c":
        return "competition", path[1]
    if len(path) >= 2 and path[0] == "competitions":
        return "competition", path[1]
    if len(path) >= 3 and path[0] == "datasets":
        return "dataset", f"{path[1]}/{path[2]}"
    if len(path) >= 3 and path[0] == "code":
        return "kernel", f"{path[1]}/{path[2]}"

    return None, None


def download(source_type, identifier, output_dir, unzip):
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nDownloading {source_type} '{identifier}' into {output_dir} ...")

    if source_type == "competition":
        api.competition_download_files(identifier, path=output_dir, quiet=False)
    elif source_type == "dataset":
        api.dataset_download_files(identifier, path=output_dir, quiet=False, unzip=False)
    elif source_type == "kernel":
        api.kernels_output(identifier, path=output_dir)

    print("Download complete.")

    if unzip:
        extract_zips(output_dir)

    print("\nAll done! Data is in:", output_dir)


def prompt_choice(prompt, options):
    """Display numbered options and return the user's choice."""
    print(f"\n{prompt}")
    for i, option in enumerate(options, 1):
        print(f"  [{i}] {option}")
    while True:
        choice = input("Enter your choice: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return int(choice)
        print(f"  Please enter a number between 1 and {len(options)}.")


def prompt_yes_no(prompt, default=True):
    """Ask a yes/no question and return True/False."""
    hint = "(Y/n)" if default else "(y/N)"
    while True:
        answer = input(f"{prompt} {hint}: ").strip().lower()
        if answer == "":
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please enter y or n.")


def interactive():
    print("=" * 50)
    print("       Kaggle Data Downloader")
    print("=" * 50)

    # Step 1: How to specify the resource
    mode = prompt_choice(
        "How would you like to specify the data source?",
        ["Paste a Kaggle URL", "Enter type and name manually"],
    )

    source_type = None
    identifier = None

    if mode == 1:
        # URL mode
        while True:
            url = input("\nPaste the Kaggle URL: ").strip()
            if not url:
                print("  URL cannot be empty.")
                continue
            source_type, identifier = parse_kaggle_url(url)
            if source_type and identifier:
                print(f"  Detected: {source_type} -> {identifier}")
                break
            print("  Could not parse that URL. Please try again.")
            print("  Supported formats:")
            print("    https://www.kaggle.com/competitions/<name>/...")
            print("    https://www.kaggle.com/datasets/<user>/<name>")
            print("    https://www.kaggle.com/code/<user>/<name>")
    else:
        # Manual mode
        type_options = ["competition", "dataset", "kernel"]
        type_choice = prompt_choice("What type of resource?", type_options)
        source_type = type_options[type_choice - 1]

        if source_type == "competition":
            identifier = input("\nEnter the competition slug (e.g. jaguar-re-id): ").strip()
        elif source_type == "dataset":
            identifier = input("\nEnter the dataset slug (e.g. username/dataset-name): ").strip()
        else:
            identifier = input("\nEnter the kernel slug (e.g. username/kernel-name): ").strip()

        if not identifier:
            sys.exit("Identifier cannot be empty.")

    # Step 2: Output directory
    default_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    custom_dir = input(f"\nDownload directory (press Enter for '{default_dir}'): ").strip()
    output_dir = custom_dir if custom_dir else default_dir

    # Step 3: Unzip?
    unzip = prompt_yes_no("\nAuto-extract zip files after download?")

    # Confirm
    print("\n" + "-" * 50)
    print("  Summary:")
    print(f"    Type       : {source_type}")
    print(f"    Identifier : {identifier}")
    print(f"    Output     : {output_dir}")
    print(f"    Auto-unzip : {'Yes' if unzip else 'No'}")
    print("-" * 50)

    if not prompt_yes_no("\nProceed with download?"):
        print("Cancelled.")
        sys.exit(0)

    # Go
    ensure_kaggle_installed()
    download(source_type, identifier, output_dir, unzip)


if __name__ == "__main__":
    interactive()
