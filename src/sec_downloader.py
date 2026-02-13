import os
from typing import List, Optional, Callable
from sec_edgar_downloader import Downloader
import glob

class SECDownloader:
    """
    Wrapper for SEC Edgar downloader with enhanced functionality.
    Downloads SEC filings and returns paths for ingestion.
    """
    
    def __init__(self, company_name: str = "Individual Researcher", email: str = "user@example.com"):
        """
        Initialize the SEC downloader.
        
        Args:
            company_name: Your company/individual name (required by SEC)
            email: Your email address (required by SEC)
        """
        self.downloader = Downloader(company_name, email)
        self.base_path = "data/sec-filings"
        
    def download_filing(
        self, 
        ticker: str, 
        filing_type: str = "10-K", 
        limit: int = 1,
        after_date: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> List[str]:
        """
        Download SEC filings for a specific company.
        
        Args:
            ticker: Stock ticker symbol (e.g., "NVDA", "TSLA")
            filing_type: Type of filing (10-K, 10-Q, 8-K, etc.)
            limit: Number of filings to download
            after_date: Only download filings after this date (YYYY-MM-DD)
            progress_callback: Optional callback function for progress updates
            
        Returns:
            List of absolute paths to downloaded PDF/HTML files
            
        Raises:
            ValueError: If ticker is invalid or no filings found
            Exception: For network or download errors
        """
        ticker = ticker.upper().strip()
        
        if not ticker:
            raise ValueError("Ticker symbol cannot be empty")
        
        if progress_callback:
            progress_callback(f"📥 Downloading {limit} {filing_type} filing(s) for {ticker}...")
        
        try:
            # Download filings
            # The library saves to: sec-edgar-filings/{ticker}/{filing_type}/
            if after_date:
                self.downloader.get(filing_type, ticker, after=after_date, limit=limit)
            else:
                # Default to recent filings (last 2 years)
                self.downloader.get(filing_type, ticker, after="2022-01-01", limit=limit)
            
            if progress_callback:
                progress_callback(f"✅ Download complete. Locating files...")
            
            # Find downloaded files
            filing_path = os.path.join("sec-edgar-filings", ticker, filing_type)
            
            if not os.path.exists(filing_path):
                raise ValueError(f"No filings found for {ticker}. Please check the ticker symbol.")
            
            # Find all text files (SEC filings are stored as .txt)
            # Pattern: sec-edgar-filings/TICKER/FILING-TYPE/*/full-submission.txt
            file_pattern = os.path.join(filing_path, "*", "full-submission.txt")
            downloaded_files = glob.glob(file_pattern)
            
            if not downloaded_files:
                raise ValueError(f"No {filing_type} filings found for {ticker}")
            
            # Convert to absolute paths
            absolute_paths = [os.path.abspath(f) for f in downloaded_files[:limit]]
            
            if progress_callback:
                progress_callback(f"📄 Found {len(absolute_paths)} filing(s)")
            
            return absolute_paths
            
        except Exception as e:
            error_msg = f"Error downloading {filing_type} for {ticker}: {str(e)}"
            if progress_callback:
                progress_callback(f"❌ {error_msg}")
            raise Exception(error_msg)
    
    def get_available_filings(self, ticker: str) -> dict:
        """
        Get information about available filings for a ticker.
        Note: This is a placeholder - the library doesn't provide this directly.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dictionary with filing information
        """
        ticker = ticker.upper().strip()
        filing_path = os.path.join("sec-edgar-filings", ticker)
        
        if not os.path.exists(filing_path):
            return {"ticker": ticker, "filings": []}
        
        # List available filing types
        filing_types = [d for d in os.listdir(filing_path) if os.path.isdir(os.path.join(filing_path, d))]
        
        return {
            "ticker": ticker,
            "filing_types": filing_types,
            "path": os.path.abspath(filing_path)
        }


def download_financials(
    ticker: str = "TSLA", 
    filing_type: str = "10-K",
    amount: int = 1,
    email: str = "user@example.com"
) -> List[str]:
    """
    Convenience function to download SEC filings.
    
    Args:
        ticker: Stock ticker symbol
        filing_type: Type of filing (10-K, 10-Q, 8-K)
        amount: Number of filings to download
        email: Your email address (required by SEC)
        
    Returns:
        List of downloaded file paths
    """
    downloader = SECDownloader(email=email)
    
    def print_progress(msg: str):
        print(msg)
    
    return downloader.download_filing(
        ticker=ticker,
        filing_type=filing_type,
        limit=amount,
        progress_callback=print_progress
    )


if __name__ == "__main__":
    # Test the downloader
    print("🚀 Testing SEC Downloader...")
    try:
        paths = download_financials("NVDA", "10-K", 1, "ahsanaj695@gmail.com")
        print(f"\n✅ Successfully downloaded {len(paths)} filing(s):")
        for path in paths:
            print(f"  📄 {path}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
