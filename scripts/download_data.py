import os
import urllib.request
import sys
import socket

# Set default socket timeout to 30 seconds to prevent indefinite hangs
socket.setdefaulttimeout(30.0)

def download_dataset():
    url = "https://s3.amazonaws.com/assets.datacamp.com/blog_assets/fake_or_real_news.csv"
    destination_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw"))
    destination_file = os.path.join(destination_dir, "fake_or_real_news.csv")
    
    # Create directory if it doesn't exist
    os.makedirs(destination_dir, exist_ok=True)
    
    # Check if the file already exists and is fully downloaded (original is ~30.7 MB, i.e., > 30MB)
    if os.path.exists(destination_file):
        size_bytes = os.path.getsize(destination_file)
        if size_bytes > 30 * 1024 * 1024:
            print(f"Dataset already exists at: {destination_file} ({size_bytes / (1024*1024):.2f} MB)")
            print("Dataset looks valid. Skipping download.")
            return
        else:
            print(f"Existing dataset file seems partial or corrupted ({size_bytes / (1024*1024):.2f} MB). Redownloading...")
            try:
                os.remove(destination_file)
            except Exception:
                pass

    print(f"Downloading dataset from: {url}")
    print(f"Saving to: {destination_file}")
    
    # Configure request with a browser-like User-Agent to prevent CDN blockages/throttling
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            total_size = int(response.info().get('Content-Length', 0))
            block_size = 1024 * 1024  # 1 MB blocks
            
            with open(destination_file, 'wb') as f:
                downloaded = 0
                while True:
                    chunk = response.read(block_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = min(100, (downloaded * 100) // total_size)
                        sys.stdout.write(f"\rDownloading... {percent}% ({downloaded / (1024*1024):.2f} MB of {total_size / (1024*1024):.2f} MB)")
                    else:
                        sys.stdout.write(f"\rDownloading... ({downloaded / (1024*1024):.2f} MB read)")
                    sys.stdout.flush()
                    
        print("\nDownload completed successfully!")
    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        # Clean up partial download
        if os.path.exists(destination_file):
            try:
                os.remove(destination_file)
            except Exception:
                pass
        sys.exit(1)

if __name__ == "__main__":
    download_dataset()
